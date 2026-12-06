"""CORR2 capture: per-step sim truth and per-chunk imagined vs executed frames (tasks/corr2.md, "Capture format").

Format: tasks/corr2.md "Capture format" and "Format addendum 2026-12-05". Step t is the observation after t policy
actions; t = 0 is the first planned observation, after warm-up. The per-step arrays have T = n_steps rows (step 0
included); action[t] is applied at step t, so action[T - 1] is NaN. Chunk c is planned at step t0[c] and imagined
frame k depicts step imag_t[c, k] = t0[c] + k, k = 0..F-1; frame 0 is the decoded context frame at t0. real_jpg and
rt_jpg hold the executed frame and its VAE round trip at the same step. Frames are agentview JPEGs at the model
resolution, in the orientation the env renders. Not saved: the first chunk (anchored on the init frame, it covers
only 12 steps) and a final chunk that depicts steps past T - 1. Camera: p = K @ (world_to_cam @ [x, 1])[:3];
(col, row) = p[:2] / p[2] has pixel centres at integers in the OpenCV pinhole image, and flip "vertical" means the
stored row is H - 1 - row.

Branches (A2): at every branch_every-th saved chunk, each (video seed, action seed) pair is predicted from the same
model state and executed open loop in a second env restored to the chunk's sim state; the main rollout continues
unchanged. br_* arrays hold them at the steps imag_t[br_c].
"""

import io
import json
from dataclasses import replace
from time import perf_counter

import numpy as np
from einops import rearrange
from PIL import Image, ImageDraw

from wam_interp.evaluations.LIBERO.environment import (
    observation_from_libero, reset_to_initial_state, restore_state, snapshot_state, step_libero,
)
from wam_interp.evaluations.provenance import synchronize_adapter
from wam_interp.experiments.libero_pilot import rng_restore, rng_snapshot

BRANCH_SEED = 500_000  # branch seeds start here above the chunk's seed, clear of every main-rollout seed
STEP_KEYS = ("eef_pos", "gripper_qpos", "obj_pos", "pred")


def jpg(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def objs(items):
    return np.array(items, dtype=object)


def unjpg(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def mae(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def camera(env, size):
    from robosuite import macros
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

    k = get_camera_intrinsic_matrix(env.sim, "agentview", size, size)
    k[:2, 2] -= 0.5  # robosuite puts the optical axis at size / 2 in edge coordinates
    flip = {1: "vertical", -1: "none"}[IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]]
    return {"name": "agentview", "K": k.tolist(),
            "world_to_cam": np.linalg.inv(get_camera_extrinsic_matrix(env.sim, "agentview")).tolist(),
            "H": size, "W": size, "flip": flip}


def project(cam, xyz):
    """[N, 3] world points -> [N, 2] (col, row) in the stored frame."""
    p = np.asarray(cam["world_to_cam"]) @ np.c_[xyz, np.ones(len(xyz))].T  # [4, N]
    uv = np.asarray(cam["K"]) @ p[:3]  # [3, N]
    uv = (uv[:2] / uv[2]).T  # [N, 2]
    if cam["flip"] == "vertical":
        uv[:, 1] = cam["H"] - 1 - uv[:, 1]
    return uv


def truth(env, obs):
    """Sim truth at one step; obs is the EnvironmentObservation the env just returned."""
    e = env.env
    return {"eef_pos": np.asarray(obs.state["eef_position"], np.float32),
            "gripper_qpos": np.asarray(obs.state["gripper_position"], np.float32),
            "obj_pos": np.stack([e.object_states_dict[n].get_geom_state()["pos"]
                                 for n in env.obj_of_interest]).astype(np.float32),  # [K, 3]
            "pred": np.array([bool(e._eval_predicate(s)) for s in e.parsed_problem["goal_state"]]),  # [P]
            "sim_state": np.asarray(env.get_sim_state(), np.float64),
            "frame": np.array(obs.cameras["agentview"], copy=True)}


class Capture:
    """Stands in for the adapter and the env reset/step functions of run_libero_episode and records the episode."""

    def __init__(self, adapter, imagine, env, branch_every, video_seeds, action_seeds):
        self.adapter, self.imagine, self.env = adapter, imagine, env
        self.branch_every, self.video_seeds, self.action_seeds = branch_every, video_seeds, action_seeds
        self.name, self.model = adapter.name, adapter.model
        self.rows, self.actions, self.chunks, self.branches = None, [], [], []

    def reset(self, env, initial_state, *, instruction, metadata):
        return reset_to_initial_state(env, initial_state, instruction=instruction, metadata=metadata)

    def step(self, env, action, *, instruction, metadata):
        out = step_libero(env, action, instruction=instruction, metadata=metadata)
        if self.rows is not None:  # warm-up steps come before begin_episode
            self.actions.append(np.asarray(action, np.float32))
            self._record(out.observation, out.success)
        return out

    def _record(self, obs, success):
        row = truth(self.env, obs)
        if row["pred"].all() != success:
            raise RuntimeError(f"LIBERO success {success} disagrees with its goal conjuncts {row['pred']}")
        self.rows.append(row)

    def begin_episode(self, observation):
        self.adapter.begin_episode(observation)
        self.imagine.reset()
        self.cam = camera(self.env, observation.cameras["agentview"].shape[0])
        self.rows = []
        self._record(observation, self.env.check_success())

    def observe_step(self, observation, action):
        self.adapter.observe_step(observation, action)

    def inference_defaults(self):
        return self.adapter.inference_defaults()

    def prepare_observation(self, observation):
        return self.adapter.prepare_observation(observation)

    def postprocess_actions(self, actions, *, environment):
        return self.adapter.postprocess_actions(actions, environment=environment)

    def predict_action(self, request):
        t0 = len(self.rows) - 1
        if not np.array_equal(self.imagine.seen(request), self.rows[t0]["frame"]):  # V3
            raise RuntimeError(f"The model's input at step {t0} is not the recorded frame")
        start = perf_counter()
        n = len(self.chunks)
        if self.branch_every and n and (n - 1) % self.branch_every == 0:  # chunk 0 is never saved
            rng = rng_snapshot()
            for v in self.video_seeds:
                for a in self.action_seeds:
                    self._branch(request, n, t0, request.seed + BRANCH_SEED + v, request.seed + BRANCH_SEED + a)
            rng_restore(rng)
        synchronize_adapter(self.adapter)
        mid = perf_counter()
        result = self.adapter.predict_action(request)
        synchronize_adapter(self.adapter)
        end = perf_counter()
        frames, steps = self.imagine.chunk(t0)
        c = {"t0": t0, "frames": frames, "steps": steps, "seed": request.seed, "branch_s": mid - start,
             "predict_s": end - mid, "decode_s": perf_counter() - end}
        print(f"chunk {len(self.chunks)} t0={t0} predict_s={c['predict_s']:.2f} decode_s={c['decode_s']:.2f} "
              f"branch_s={c['branch_s']:.2f} branches={len(self.branches)}", flush=True)
        self.chunks.append(c)
        return result

    def _branch(self, request, n, t0, video_seed, action_seed):
        """Predict with other seeds from the same model state and execute open loop from the chunk's sim state."""
        result = self.adapter.predict_action(replace(request, seed=video_seed), action_seed=action_seed)
        frames, steps = self.imagine.chunk(t0)
        commands = self.adapter.postprocess_actions(result.actions, environment="libero")
        prompt = request.observation.prompt
        # Run the branch in the main env from an exact snapshot (MjData + robosuite's controller, gripper and
        # observable state), then restore: re-setting sim_state alone left a 4-8 mm drift (smoke 25244).
        snap = snapshot_state(self.env)
        rows = [self.rows[t0]]
        for command in commands:
            rows.append(truth(self.env, step_libero(self.env, command, instruction=prompt, metadata={}).observation))
        restore_state(self.env, snap)
        self.branches.append({"c": n, "t0": t0, "video_seed": video_seed, "action_seed": action_seed, "frames": frames,
                              "steps": steps, "rows": rows, "actions": np.asarray(commands, np.float32)})

    def finish(self):
        """After the episode: a last chunk that ran to its end was never encoded by the model; encode it for rt_jpg."""
        if self.chunks[-1]["steps"][-1] == len(self.rows) - 1 and len(self.imagine.recon) < len(self.rows):
            self.imagine.flush(self.adapter._frames)

    def saved(self):
        """Indices of the chunks written: F frames (not the anchored first chunk), none past the last step."""
        return [i for i, c in enumerate(self.chunks) if len(c["steps"]) == self.imagine.F and
                c["steps"][-1] < len(self.rows)]

    def arrays(self):
        """The npz contents. V10: imagined, executed and round-trip frames are all taken at imag_t."""
        T, F, H = len(self.rows), self.imagine.F, self.adapter.action_horizon
        keep = self.saved()
        chunks = [self.chunks[i] for i in keep]
        out = {k: np.stack([r[k] for r in self.rows]) for k in (*STEP_KEYS, "sim_state")}
        out["action"] = np.full((T, 7), np.nan, np.float32)
        out["action"][:T - 1] = np.stack(self.actions)  # [T - 1, 7]
        out["t0"] = np.array([c["t0"] for c in chunks], np.int64)  # [C]
        out["imag_t"] = np.array([c["steps"] for c in chunks], np.int64).reshape(len(chunks), F)  # [C, F]
        out["vseed"] = out["aseed"] = np.array([c["seed"] for c in chunks], np.int64)  # coupled main rollout
        if (out["imag_t"][:, 0] != out["t0"]).any() or (out["imag_t"] > out["t0"][:, None] + H).any():
            raise RuntimeError("Imagined frames must start at t0 and lie inside their chunk")
        frames, recon = [r["frame"] for r in self.rows], self.imagine.recon
        if out["imag_t"].size and out["imag_t"].max() >= len(recon):
            raise RuntimeError("A saved chunk has steps without a round trip")
        out["imag_jpg"] = objs([jpg(f) for c in chunks for f in c["frames"]])
        out["real_jpg"] = objs([jpg(frames[s]) for s in out["imag_t"].ravel()])
        out["rt_jpg"] = objs([jpg(recon[s]) for s in out["imag_t"].ravel()])
        index = {c: i for i, c in enumerate(keep)}
        bs = [b for b in self.branches if b["c"] in index]
        out["br_c"] = np.array([index[b["c"]] for b in bs], np.int64)  # [B]
        out["br_vseed"] = np.array([b["video_seed"] for b in bs], np.int64)
        out["br_aseed"] = np.array([b["action_seed"] for b in bs], np.int64)
        if any(not np.array_equal(b["steps"], out["imag_t"][index[b["c"]]]) or len(b["rows"]) != F for b in bs):
            raise RuntimeError("A branch does not cover its chunk's imagined steps")
        out["br_imag_jpg"] = objs([jpg(f) for b in bs for f in b["frames"]])  # [B * F]
        out["br_real_jpg"] = objs([jpg(r["frame"]) for b in bs for r in b["rows"]])
        for k in STEP_KEYS:  # [B, F, ...]
            out["br_" + k] = np.array([[r[k] for r in b["rows"]] for b in bs], out[k].dtype).reshape(
                len(bs), F, *out[k].shape[1:])
        return out

    def sidecar(self, meta):
        e = self.env.env
        side = {**meta, "objects": list(self.env.obj_of_interest),
                "predicates": ["(" + " ".join(s) + ")" for s in e.parsed_problem["goal_state"]],
                "camera": self.cam,
                "imagined": {"fps_mapping": self.imagine.fps_mapping, "frames_per_chunk": self.imagine.F,
                             "offset": self.imagine.offset},
                "round_trip": "rt_jpg: the executed frame at imag_t encoded and decoded by the model's VAE in the "
                              "same causal stream (a last chunk run to its end is encoded after the episode)",
                "dropped_first_chunk": 0 not in self.saved(),
                "dropped_last_chunk": bool(self.chunks[-1]["steps"][-1] > len(self.rows) - 1),
                "branch": None}
        if self.branch_every:
            side["branch"] = {
                "every": self.branch_every, "seed_offset": BRANCH_SEED,
                "video_seeds": [int(v) for v in self.video_seeds], "action_seeds": [int(a) for a in self.action_seeds],
                "description": "At saved chunks c with c % every == 0, for each (video, action) seed offset pair, "
                               "the model predicts from the same state with request seed + seed_offset + offset for "
                               "the video and the action noise; the chunk runs open loop in a second env restored "
                               "to sim_state[t0[c]]. br_c [B] chunk index, br_vseed / br_aseed [B], br_imag_jpg / "
                               "br_real_jpg [B*F], br_eef_pos / br_gripper_qpos / br_obj_pos / br_pred [B, F, ...] "
                               "at the steps imag_t[br_c]. The main rollout's vseed = aseed (coupled)."}
        return side

    def write(self, stem, meta):
        stem.parent.mkdir(parents=True, exist_ok=True)
        for path in (stem.with_suffix(".npz"), stem.with_suffix(".json")):
            if path.exists():
                raise FileExistsError(f"{path} is from an earlier run")
        np.savez_compressed(stem.with_suffix(".npz"), **self.arrays())
        stem.with_suffix(".json").write_text(json.dumps(self.sidecar(meta), indent=1))


class LingbotImagery:
    """Decodes LingBot-VA latents with its own Wan2.2 VAE as one causal stream, so decoded frame i is step i.

    The latents the model encodes from executed frames advance the decoder cache (their decodes are the round trip);
    each predicted chunk is decoded from that cache, which is then restored. Only the agentview half is decoded.
    """
    F = 17
    offset = list(range(17))
    fps_mapping = ("Decoded video runs at the control rate: imag_t = t0 + offset. Frame 0 is the decoded context "
                   "frame at t0 (the model's cached real latent); predicted latent j of a chunk decodes to the "
                   "observations after actions 4j+1..4j+4, frames 4j+1..4j+4, so latent ends are offsets 4, 8, 12, "
                   "16. The first chunk (latent 0 is the observed anchor, 12 actions follow) is not saved.")

    def __init__(self, rt):
        import torch

        self.rt = rt
        encode, infer = rt.encode_frames, rt.infer_chunk

        def encode_frames(frames):
            z = encode(frames)
            self.real.append(z)
            return z

        def infer_chunk(*args, **kwargs):
            actions, self.pred = infer(*args, **kwargs)
            return actions, self.pred

        rt.encode_frames, rt.infer_chunk = encode_frames, infer_chunk
        cfg = rt.vae.config
        self.mean = torch.tensor(cfg.latents_mean, device=rt.device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(cfg.latents_std, device=rt.device).view(1, -1, 1, 1, 1)

    def reset(self):
        self.cache = [None] * self.rt.vae._cached_conv_counts["decoder"]
        self.first, self.real, self.pred, self.recon = True, [], None, []

    def decode(self, z):
        """z [1, 48, n, h, w * cams] normalized latents -> [frames, H, W, 3] uint8 agentview, env orientation."""
        import torch
        from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

        vae = self.rt.vae
        z = z[..., :z.shape[-1] // len(self.rt.config.obs_cam_keys)]  # agentview is the left half
        x = vae.post_quant_conv((z.float() * self.std + self.mean).to(vae.dtype))
        out = []
        for i in range(x.shape[2]):  # one latent at a time, as AutoencoderKLWan._decode does
            out.append(vae.decoder(x[:, :, i:i + 1], feat_cache=self.cache, feat_idx=[0], first_chunk=self.first))
            self.first = False
        video = unpatchify(torch.cat(out, 2), vae.config.patch_size).clamp(-1, 1)  # [1, 3, frames, H, W]
        rgb = ((video[0].float() + 1) * 127.5).round().byte()
        return rearrange(rgb, "c t h w -> t h w c").flip(1).cpu().numpy()  # the model sees env frames flipped

    def seen(self, request):
        """The agentview frame the model was given, as uint8 in env orientation."""
        rgb = ((request.observation.image[0].float() + 1) * 127.5).round().byte()  # [3, H, W]
        return rearrange(rgb, "c h w -> h w c").flip(0).numpy()

    def chunk(self, t0):
        import torch

        with torch.no_grad():
            anchor = self.rt.frame_st_id == 0
            if anchor:  # each prediction at step 0 encodes the anchor again; all must match
                if any(not torch.equal(z, self.pred[:, :, :1]) for z in self.real):
                    raise RuntimeError("Predicted latent 0 is not the encoded anchor")
                if not self.recon:
                    self.recon.extend(self.decode(self.pred[:, :, :1]))
            else:
                for z in self.real:
                    self.recon.extend(self.decode(z))
            self.real = []
            if len(self.recon) != t0 + 1:  # V10: decoded frame i is step i
                raise RuntimeError(f"{len(self.recon)} decoded real frames at step {t0}")
            cache, first = list(self.cache), self.first
            video = self.decode(self.pred[:, :, 1:] if anchor else self.pred)
            self.cache, self.first = cache, first
        video = np.concatenate([self.recon[t0][None], video])  # frame 0: the decoded context frame at t0
        if len(video) != (13 if anchor else self.F):
            raise RuntimeError(f"Chunk at {t0} decoded {len(video)} frames")
        return video, t0 + np.arange(len(video))

    def flush(self, frames):
        """Encode executed frames the model never consumed (frames as the adapter queues them) into the round trip."""
        import torch

        with torch.no_grad():
            self.rt.encode_frames(frames)
            for z in self.real:
                self.recon.extend(self.decode(z))
        self.real = []


def align(cap):
    """G-align (A4, V7): per chunk, the step offset that minimizes frame error against the executed frames."""
    real = [r["frame"] for r in cap.rows]
    recon, T, H = cap.imagine.recon, len(real), cap.adapter.action_horizon
    px = project(cap.cam, np.stack([r["eef_pos"] for r in cap.rows]))  # [T, 2]
    lags = np.arange(-8, 9)
    rows = []
    for c in [cap.chunks[i] for i in cap.saved()]:
        s, t0 = c["steps"], c["t0"]
        ends = (s - t0 > 0) & ((s - t0) % 4 == 0)  # latent ends (A4)
        ok = ends & (s + lags[0] >= 0) & (s + lags[-1] < T)  # frames with every lag in range
        last = min(t0 + H, T - 1)
        row = {"t0": t0, "motion_px": float(np.linalg.norm(np.diff(px[t0:last + 1], axis=0), axis=1).sum())}
        if ok.any():
            imag = [np.mean([mae(f, real[t + L]) for f, t in zip(c["frames"][ok], s[ok])]) for L in lags]
            row["imag_best"] = int(lags[np.argmin(imag)])
            if (s[ok] < len(recon)).all():
                rt = [np.mean([mae(recon[t], real[t + L]) for t in s[ok]]) for L in lags]
                row["rt_best"] = int(lags[np.argmin(rt)])
                row["rt_mae0"], row["imag_mae0"] = float(rt[8]), float(imag[8])
        k = np.flatnonzero(ends)[0]  # the first latent end
        if s[k] + 8 < T:  # first imagined latent end vs the executed frame 8 steps later
            row["f0_mapped"], row["f0_plus8"] = mae(c["frames"][k], real[s[k]]), mae(c["frames"][k], real[s[k] + 8])
        rows.append(row)
    high = [r for r in rows if r["motion_px"] >= 16 and "rt_best" in r]  # >= 1 px per step
    f0 = [r for r in rows if "f0_mapped" in r]
    frac = lambda rs, key, fn: float(np.mean([fn(r[key]) for r in rs])) if rs else None
    summary = {
        "high_motion_chunks": len(high), "chunks": len(rows),
        "rt_offset0_frac": frac(high, "rt_best", lambda b: b == 0),
        "imag_offset0_frac": frac(high, "imag_best", lambda b: b == 0),
        "imag_offset_within4_frac": frac(high, "imag_best", lambda b: abs(b) <= 4),
        "rt_mae0_mean": frac(high, "rt_mae0", float), "imag_mae0_mean": frac(high, "imag_mae0", float),
        "f0_n": len(f0), "f0_mapped_mean": frac(f0, "f0_mapped", float), "f0_plus8_mean": frac(f0, "f0_plus8", float),
        "f0_closer_frac": float(np.mean([r["f0_mapped"] < r["f0_plus8"] for r in f0])) if f0 else None}
    summary["gate_rt_pass"] = summary["rt_offset0_frac"] is not None and summary["rt_offset0_frac"] >= 0.9
    return {"summary": summary, "chunks": rows}


def projection(env, cap, steps):
    """V5: re-render steps from the saved sim state; the projected EEF must land on the gripper's segmentation."""
    import mujoco
    from robosuite import macros
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
    from wam_interp.experiments.physical_relocation import object_geometry_ids

    c, cam = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION], cap.cam
    other = {**cam, "flip": "none" if cam["flip"] == "vertical" else "vertical"}
    rows = []
    for t in steps:
        row = cap.rows[t]
        raw = env.regenerate_obs_from_state(row["sim_state"])
        model = env.sim.model
        geoms = object_geometry_ids(model, model.body_name2id("gripper0_right_gripper"))
        seg = env.sim.render(camera_name=cam["name"], height=cam["H"], width=cam["W"], segmentation=True)[::c]
        rc = np.argwhere((seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 1], geoms))  # [N, 2]
        out = {"t": int(t), "mask_px": len(rc), "rerender_mae": mae(raw["agentview_image"], row["frame"]),
               "eef_err_m": float(np.abs(raw["robot0_eef_pos"] - row["eef_pos"]).max())}
        for name, cm in (("", cam), ("other_flip_", other)):
            col, r = project(cm, row["eef_pos"][None])[0]
            if len(rc):
                out[name + "dist_px"] = float(np.hypot(rc[:, 0] - r, rc[:, 1] - col).min())
                out[name + "in_box"] = bool(rc[:, 0].min() - 1 <= r <= rc[:, 0].max() + 1
                                            and rc[:, 1].min() - 1 <= col <= rc[:, 1].max() + 1)
        rows.append(out)
    seen = [r for r in rows if r["mask_px"]]
    summary = {"checked": len(rows), "gripper_visible": len(seen),
               "in_box_frac": float(np.mean([r["in_box"] for r in seen])),
               "median_dist_px": float(np.median([r["dist_px"] for r in seen])),
               "max_dist_px": float(np.max([r["dist_px"] for r in seen])),
               "other_flip_in_box_frac": float(np.mean([r["other_flip_in_box"] for r in seen])),
               "max_rerender_mae": float(np.max([r["rerender_mae"] for r in rows])),
               "max_eef_err_m": float(np.max([r["eef_err_m"] for r in rows]))}
    # The EEF site sits between the fingers, so with the gripper open it lies a few pixels from the nearest gripper
    # pixel (median 3.7-4.0 px at 128 px in smoke 25251); pass = inside the gripper box, and the wrong flip is not.
    summary["pass"] = summary["in_box_frac"] == 1.0 and summary["other_flip_in_box_frac"] <= 0.5
    return {"summary": summary, "steps": rows}


def overlays(npz, cam, directory, stem):
    """V5 images: projected executed EEF on the saved real and imagined frames at t0 and t0 + 16, three chunks."""
    directory.mkdir(parents=True, exist_ok=True)
    F, C = npz["imag_t"].shape[1], len(npz["t0"])
    paths = []
    for c in sorted({min(1, C - 1), C // 2, max(C - 2, 0)}):
        panels = []
        for k in (0, F - 1):
            t = int(npz["imag_t"][c, k])
            col, row = project(cam, npz["eef_pos"][t][None].astype(np.float64))[0]
            for key in ("real_jpg", "imag_jpg"):
                im = Image.fromarray(unjpg(npz[key][c * F + k])).resize((cam["W"] * 3, cam["H"] * 3), Image.NEAREST)
                x, y = (col + 0.5) * 3, (row + 0.5) * 3
                ImageDraw.Draw(im).ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 0, 0), width=2)
                panels.append(np.asarray(im)[::-1] if cam["flip"] == "vertical" else np.asarray(im))  # shown upright
        sheet = Image.fromarray(np.concatenate(panels, axis=1))
        t0 = int(npz["t0"][c])
        ImageDraw.Draw(sheet).text((4, 4), f"chunk {c}: real | imagined at t0={t0}, then at {t0 + F - 1} "
                                           "(red: executed EEF; shown upright)", fill=(255, 255, 0))
        path = directory / f"{stem}_c{c:02d}.png"
        sheet.save(path)
        paths.append(str(path))
    return paths
