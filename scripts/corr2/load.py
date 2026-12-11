"""CORR2 capture files: load and validate one episode, decode JPEGs, project world points to pixels.

Format: corr2.md "Capture format" and "Format addendum 2026-12-05" (rt_jpg, seeds, branches, category).
"""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from einops import rearrange
from PIL import Image

from .vlm import TASKS

STRIDE = 4  # env steps per latent frame: primary comparisons at latent-frame ends (A4)
ID_SUITE = "libero_10"
# camera.flip maps the pinhole image of K and world_to_cam (OpenCV axes: x right, y down, z forward) to the saved
# frames as (flip rows, flip columns). robosuite's OpenGL render is "vertical"; LIBERO's 180-degree view is "both".
FLIPS = {"none": (False, False), "vertical": (True, False), "horizontal": (False, True), "both": (True, True)}


def task_index(bddl_file):
    stem = Path(bddl_file).stem
    hits = [i for i, name in enumerate(TASKS) if stem == name or stem.startswith(name + "_")]
    if len(hits) != 1:
        raise ValueError(f"{stem} is not one libero_10 task")
    return hits[0]


def episode(path):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=True) as z:
        a = {k: z[k] for k in z.files if k != "sim_state"}
    T, K, P = meta["n_steps"], len(meta["objects"]), len(meta["predicates"])
    F, C, B = meta["imagined"]["frames_per_chunk"], len(a["t0"]), len(a["br_c"])
    shapes = {"eef_pos": (T, 3), "gripper_qpos": (T, 2), "obj_pos": (T, K, 3), "pred": (T, P), "action": (T, 7),
              "t0": (C,), "imag_t": (C, F), "imag_jpg": (C * F,), "real_jpg": (C * F,), "rt_jpg": (C * F,),
              "vseed": (C,), "aseed": (C,), "br_c": (B,), "br_vseed": (B,), "br_aseed": (B,), "br_imag_jpg": (B * F,),
              "br_real_jpg": (B * F,), "br_eef_pos": (B, F, 3), "br_gripper_qpos": (B, F, 2), "br_obj_pos": (B, F, K, 3),
              "br_pred": (B, F, P)}
    for k, s in shapes.items():
        if a[k].shape != s:
            raise ValueError(f"{path.name}: {k} has shape {a[k].shape}, expected {s}")
    if a["pred"].dtype != bool or len(meta["imagined"]["offset"]) != F:
        raise ValueError(f"{path.name}: pred must be bool and offset must have F entries")
    t0, it = a["t0"].astype(int), a["imag_t"].astype(int)
    hi = np.append(t0[1:], min(t0[-1] + meta["replan_steps"], T - 1))  # [C] last env step inside each chunk
    off = it - t0[:, None]  # [C, F]
    if (np.diff(t0) <= 0).any() or (np.diff(it, axis=1) <= 0).any():
        raise ValueError(f"{path.name}: t0 and imag_t must increase")
    if (off[:, 0] != 0).any():
        raise ValueError(f"{path.name}: imagined frame 0 must depict t0 (tracker seed and persistence frame)")
    if (it > hi[:, None]).any():
        raise ValueError(f"{path.name}: an imagined frame depicts a step outside its chunk")
    if (off[:, -1] % STRIDE).any() or not ((off % STRIDE == 0) & (off > 0)).any(1).all():
        raise ValueError(f"{path.name}: every chunk needs latent-end frames and must end on one")
    if not ((a["br_c"] >= 0) & (a["br_c"] < C)).all():
        raise ValueError(f"{path.name}: br_c outside the chunks")
    eef, obj = a["eef_pos"].astype(float), a["obj_pos"].astype(float)
    t_br = t0[a["br_c"]]  # [B] each branch starts from the restored snapshot at its chunk's t0
    if (np.abs(a["br_eef_pos"][:, 0] - eef[t_br]).max(initial=0) > 1e-4
            or np.abs(a["br_obj_pos"][:, 0] - obj[t_br]).max(initial=0) > 1e-4):
        raise ValueError(f"{path.name}: a branch does not start from its chunk's t0 state")
    if meta["camera"]["flip"] not in FLIPS:
        raise ValueError(f"{path.name}: camera.flip must be one of {sorted(FLIPS)}")
    task, init = task_index(meta["bddl_file"]), meta["init_id"]
    ood = meta["suite"] != ID_SUITE
    if (meta["category"] == "id") == ood:
        raise ValueError(f"{path.name}: category must be 'id' exactly for {ID_SUITE}")
    return SimpleNamespace(
        meta=meta, stem=path.stem, suite=meta["suite"], task=task, ood=ood, factor=meta["category"] if ood else None,
        success=bool(meta["success"]), T=T,
        cluster=Path(meta["bddl_file"]).stem if ood else f"t{task}_i{init}",  # A6: seeds nested in the cluster
        objects=list(meta["objects"]), cam=meta["camera"], eef=eef, grip=a["gripper_qpos"].astype(float), obj=obj,
        pred=a["pred"], act=a["action"].astype(float), t0=t0, it=it, hi=hi,
        state=np.concatenate([eef, a["gripper_qpos"], rearrange(obj, "t k d -> t (k d)")], 1),  # [T, 5 + 3K]
        jpg={s: rearrange(a[f"{s}_jpg"], "(c f) -> c f", f=F) for s in ("imag", "real", "rt")},
        br_c=a["br_c"].astype(int), br_vseed=a["br_vseed"], br_aseed=a["br_aseed"],
        br_jpg=rearrange(a["br_imag_jpg"], "(b f) -> b f", f=F), br_eef=a["br_eef_pos"].astype(float))


def frames(jpgs, cam):
    """[n] JPEG bytes -> [n, H, W, 3] uint8."""
    out = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in jpgs])
    if out.shape[1:] != (cam["H"], cam["W"], 3):
        raise ValueError(f"frame shape {out.shape[1:]} != camera {cam['H']}x{cam['W']}")
    return out


def upright(fr, cam):
    """[..., H, W, 3] saved frames -> the pinhole view (camera.flip undone): what the VLM and human labelers see."""
    rows, cols = FLIPS[cam["flip"]]
    return np.ascontiguousarray(fr[..., ::-1 if rows else 1, ::-1 if cols else 1, :])


def project(pts, cam):
    """[..., 3] world points -> [..., 2] (x = column, y = row) in saved-frame pixels, pixel centers at integers."""
    K, w2c = np.asarray(cam["K"], float), np.asarray(cam["world_to_cam"], float)
    p = pts @ w2c[:3, :3].T + w2c[:3, 3]  # [..., 3] camera frame
    if (p[..., 2] <= 0).any():
        raise ValueError("point behind the camera")
    uv = p @ K.T
    x, y = uv[..., 0] / uv[..., 2], uv[..., 1] / uv[..., 2]
    rows, cols = FLIPS[cam["flip"]]
    return np.stack([cam["W"] - 1 - x if cols else x, cam["H"] - 1 - y if rows else y], -1)


def grid(ep):
    """[C, F] latent-end frames after t0: the frames every primary comparison uses (A4)."""
    off = ep.it - ep.t0[:, None]
    return (off % STRIDE == 0) & (off > 0)


def label_frames(ep):
    """[C, F] latent-end frames plus frame 0 (t0): the frames that get holding labels."""
    return (ep.it - ep.t0[:, None]) % STRIDE == 0
