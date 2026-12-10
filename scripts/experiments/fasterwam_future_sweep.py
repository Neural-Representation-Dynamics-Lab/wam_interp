"""Faster-WAM imagined-future experiments on LIBERO observations (stage 3, open loop).

  future  decode the imagined future (one-step estimate and full 10-step video) for the
          scene's instruction and other instructions; record the real future by executing
          each instruction's own 32-action chunk in the simulator; inject real or still
          futures at noise level sigma; extra video denoising; seed-averaged caches; time
          order of the imagined frames (RoPE time relabelling)
  heads   per-head (layer 28 and all layers), per-spatial-position and per-camera future
          swaps toward another instruction; action->video attention maps; camera knockouts
  axes    swap only at some action denoising steps; K/V gain; proprio swaps; instruction
          paraphrase / empty / shuffled; action-step and video-frame counts; same-task
          other-layout donors
  content future content (real / generated / one-step imagined, of the scene's or a donor
          instruction) x the instruction used to encode it, at noise level sigma; only the
          future tokens are replaced, the action text stays the scene's

See docs/fasterwam_kv_experiments.md (stage 3) for methodology and outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fasterwam_kv_sweep as kv  # noqa: E402

from wam_interp.evaluations.LIBERO.appearance import EDITS  # noqa: E402

EXPERIMENTS = ("future", "heads", "axes", "content", "frames", "scripted", "scrub", "drive", "grip", "text", "tk",
               "speed", "jump", "pshift", "present", "late", "layer", "head", "headko", "capture", "rot", "rescue",
               "objy", "steer", "mix", "dream")
NO_CAPTURE = {"heads", "axes", "frames", "scrub", "text"}   # experiments that need no simulator-rendered futures
# Mean |difference| in gray levels for "same image": repeat EGL renders differ by ~0.001 (L40); re-rendering a
# restored state differs from the step-time render by ~0.06 (job 17441); render-only edits change 20-30.
RENDER_TOL = 0.5
# Scripted out-of-distribution motions: constant end-effector velocity commands (xyz direction), gripper open.
SCRIPTED = {"px": (1, 0, 0), "nx": (-1, 0, 0), "py": (0, 1, 0), "ny": (0, -1, 0), "pz": (0, 0, 1),
            "pxpy": (0.7071, 0.7071, 0)}
SCRIPTED_SPEED = 0.3
DRIVE = {"pz": SCRIPTED["pz"], "py": SCRIPTED["py"], "nx": SCRIPTED["nx"]}   # closed-loop OOD drives
# "rescue" experiment: planar reach renders toward a target xy, command = clip(REACH_GAIN * error_m, +-SCRIPTED_SPEED)
# (about 0.9 cm per command unit per step, JMP2), so about half the error closes per step; renders stop within RESCUE_TOL
REACH_GAIN, RESCUE_TOL = 50.0, 0.02
RESCUE_ARMS = ("native", "correct", "wrong", "still")
# "tk" experiment: arm still, the black bowl moves TK_DIST metres along a direction (free joint set every step)
TELEKINESIS = {"tk_pz": (0, 0, 1), "tk_pzpy": (0, 0.7071, 0.7071)}
TK_DIST = 0.15


def speed_commands(direction, speed: float, horizon: int) -> np.ndarray:
    return np.tile(np.r_[speed * np.asarray(direction, float), 0, 0, 0, -1.0], (horizon, 1)).astype(np.float32)


def scripted_commands(direction, horizon: int) -> np.ndarray:
    return speed_commands(direction, SCRIPTED_SPEED, horizon)


# "rot" experiment (--rot-speeds): arm position still, the end effector rotates at a constant command rate about an axis
ROT_AXES = {"rz": (0, 0, 1), "rx": (1, 0, 0)}


def rot_commands(axis, speed: float, horizon: int) -> np.ndarray:
    return np.tile(np.r_[0, 0, 0, speed * np.asarray(axis, float), -1.0], (horizon, 1)).astype(np.float32)


# "speed" experiment (--speeds): the same straight motions at several speeds (dose-response of following)
SPEED_DIRS = ("pz", "py")
CAMERAS = ("agent", "wrist")   # --camera-split: only this camera of the model's two-camera frame shows the motion


def camera_hybrid(adapter, moving, still, keep: str) -> np.ndarray:
    """Frames [F, H, W, 3] (model_rgb layout) taken from ``moving`` inside camera ``keep`` and from ``still`` elsewhere."""
    t = adapter.transforms
    if t.num_cameras != 2:
        raise ValueError("--camera-split needs the two-camera model input")
    axis = 2 if t.concat_multi_camera == "horizontal" else 1
    cut = int(t.image_meta[0]["shape"][axis])                  # agentview width (horizontal) or height (vertical)
    region = [slice(None)] * 4
    region[axis] = slice(0, cut) if keep == "agent" else slice(cut, None)
    out = np.array(still)
    out[tuple(region)] = np.asarray(moving)[tuple(region)]
    return out


def content_plan(args):
    """The content grid: --sigmas below 1 x --content-sources (gen_rt = generated future through pixels)."""
    from wam_interp.experiments.future_units import ContentPlan

    return ContentPlan(sigmas=tuple(s for s in args.sigmas if s != 1.0),
                       sources=tuple(s for s in args.content_sources if s != "gen_rt"),
                       round_trip="gen_rt" in args.content_sources)


def add_camera_hybrids(futures: dict, obs_id: str, adapter, args) -> None:
    """scripted:<speed motion>@<camera>: the motion's render in that camera, the still render in the other."""
    still = futures[(obs_id, "scripted:still")]["frames"]
    for name in [f"{d}_v{v:g}" for d in SPEED_DIRS for v in args.speeds]:
        moving = futures[(obs_id, f"scripted:{name}")]
        for cam in CAMERAS:
            futures[(obs_id, f"scripted:{name}@{cam}")] = {
                **moving, "frames": camera_hybrid(adapter, moving["frames"], still, cam)}


def add_body_hybrids(futures: dict, obs_id: str, adapter, args, render) -> None:
    """scripted:<still | motion@agent>~<edit>: ``render(name, edit) -> (frames, eef)`` with the edit's robot parts
    hidden, used in the agentview only (wrist view from the unedited still render, so the wrist shows no motion)."""
    still = futures[(obs_id, "scripted:still")]["frames"]
    for name in ["still", *[f"{d}_v{v:g}" for d in SPEED_DIRS for v in args.speeds]]:
        plain = futures[(obs_id, f"scripted:{name}")]
        for edit in args.body_edits:
            frames, eef = render(name, edit)
            futures[(obs_id, f"scripted:{name if name == 'still' else name + '@agent'}~{edit}")] = {
                **plain, "frames": camera_hybrid(adapter, frames, still, "agent"),
                "physics_identical": bool(np.array_equal(eef, plain["eef"]))}


def body_pixels(env, edit: str, resolution: int) -> tuple[int, int]:
    """Agentview pixels showing the edit's geoms in the current state: (unedited, edited); segmentation render."""
    import mujoco

    from wam_interp.evaluations.LIBERO import appearance

    sim = env.env.sim
    ids = appearance.hidden_geoms(sim.model._model, edit)

    def count():
        seg = sim.render(resolution, resolution, camera_name="agentview", segmentation=True)   # [H, W, 2] (type, id)
        return int((np.isin(seg[..., 1], ids) & (seg[..., 0] == mujoco.mjtObj.mjOBJ_GEOM)).sum())

    before = count()
    undo = appearance.apply(sim.model._model, edit)
    try:
        return before, count()
    finally:
        undo()


FIGHT = ("py", "ny")   # --camera-fight: the agentview shows one of these motions, the wrist view the other
PSHIFT_FUTURES = ("jump_0", "jump_py12", "jump_ny12")   # "pshift": futures read under shifted proprio
LAYER_FUTURES = ("jump_0", "jump_py12", "jump_ny12", "jump_py18", "jump_ny18")   # "layer": jump_0 is the base
INJECT_SIGMA = 0.5                                       # "pshift" / "present": noise level of the injected renders
STEER_SPEED = 0.3   # "steer" / "mix": speed of the straight motion renders (SP1: followed at about full scale here)
# "dream": present images tried at a later real state: the t = 0 image (raw and through the VAE), the model's own
# decoded imagination of that step (capture seed, i.e. the noise of the executed chunk), another seed's, the real
# video through the VAE, and the dream in one camera only
DREAM_IMAGES = ("frozen", "frozen_vae", "dream", "other", "recon", "dream@agent", "dream@wrist")
DREAM_OTHER = 1000   # "dream": seed offset of the unmatched imagination


def steer_scripts(horizon: int) -> dict:
    """"steer" / "mix": the still render, straight SPEED_DIRS motions at STEER_SPEED and their command midpoint."""
    return {"still": speed_commands(SCRIPTED["pz"], 0.0, horizon),
            **{f"{d}_v{STEER_SPEED:g}": speed_commands(SCRIPTED[d], STEER_SPEED, horizon) for d in SPEED_DIRS},
            "mid": speed_commands(np.mean([SCRIPTED[d] for d in SPEED_DIRS], 0), STEER_SPEED, horizon)}


LATE_STEPS = (6, 12)   # "late": still for the first half of the horizon (latent frame 1), then a sideways move


def late_scripts(horizon: int) -> dict:
    """"late" experiment: name -> commands still for horizon // 2 steps, then n steps at SCRIPTED_SPEED (late_0 =
    still), so only the second imagined latent frame shows the move."""
    out = {"late_0": speed_commands(SCRIPTED["pz"], 0.0, horizon)}
    for d in FIGHT:
        for n in LATE_STEPS:
            c = speed_commands(SCRIPTED["pz"], 0.0, horizon)
            c[horizon // 2:horizon // 2 + n, :3] = SCRIPTED_SPEED * np.asarray(SCRIPTED[d], np.float32)
            out[f"late_{d}{n}"] = c
    return out


def jump_scripts(args) -> dict:
    """"jump" experiment: name -> the unrecorded pre-move (--jump-dirs x --jump-steps at SCRIPTED_SPEED; jump_0 = none)."""
    out = {"jump_0": np.zeros((0, 7), np.float32)}
    for d in args.jump_dirs:
        out |= {f"jump_{d}{n}": scripted_commands(SCRIPTED[d], n) for n in args.jump_steps}
    return out


def add_camera_fight(futures: dict, obs_id: str, adapter, args) -> None:
    """scripted:<d>_v<v>@fight: the agentview from the render of motion d, the wrist view from the opposite motion
    at the same speed (target and EEF are the agentview's motion)."""
    for v in args.speeds:
        for d, other in (FIGHT, FIGHT[::-1]):
            mine, theirs = (futures[(obs_id, f"scripted:{x}_v{v:g}")] for x in (d, other))
            futures[(obs_id, f"scripted:{d}_v{v:g}@fight")] = {
                **mine, "frames": camera_hybrid(adapter, mine["frames"], theirs["frames"], "agent")}


# "grip" experiment (--grip-at): arm still, gripper closes at the given steps of the 32-step future
# "text" experiment: untrained directional instructions (no LIBERO-Goal task asks for these motions)
OOD_TEXTS = {"up": "lift the gripper straight up", "down": "lower the gripper straight down",
             "left": "move the gripper to the left", "right": "move the gripper to the right",
             "forward": "move the gripper forward", "back": "move the gripper backward"}


def grip_commands(close_at: int, horizon: int) -> np.ndarray:
    out = np.zeros((horizon, 7), np.float32)
    out[:, 6] = np.where(np.arange(horizon) >= close_at, 1.0, -1.0)
    return out


def renders_match(a, b) -> bool:
    return float(np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)).mean()) < RENDER_TOL

PARAPHRASES = {
    "pick up the black bowl between the plate and the ramekin and place it on the plate":
        "grab the black bowl that sits between the ramekin and the plate, then put it on the plate",
    "pick up the black bowl next to the ramekin and place it on the plate":
        "take the black bowl beside the ramekin and set it on the plate",
    "pick up the black bowl from table center and place it on the plate":
        "lift the black bowl in the middle of the table and put it onto the plate",
    "pick up the black bowl on the cookie box and place it on the plate":
        "take the black bowl sitting on the cookie box and set it down on the plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate":
        "get the black bowl out of the wooden cabinet's top drawer and put it on the plate",
    "pick up the black bowl on the ramekin and place it on the plate":
        "lift the black bowl off the ramekin and set it on the plate",
    "pick up the black bowl next to the cookie box and place it on the plate":
        "grab the black bowl beside the cookie box and put it on the plate",
    "pick up the black bowl on the stove and place it on the plate":
        "take the black bowl off the stove and place it onto the plate",
    "pick up the black bowl next to the plate and place it on the plate":
        "pick the black bowl beside the plate and put it on top of the plate",
    "pick up the black bowl on the wooden cabinet and place it on the plate":
        "take the black bowl from the top of the wooden cabinet and set it on the plate",
    "open the middle drawer of the cabinet": "pull open the cabinet's middle drawer",
    "put the bowl on the stove": "place the bowl onto the stove",
    "put the wine bottle on top of the cabinet": "set the wine bottle on the cabinet's top",
    "open the top drawer and put the bowl inside": "pull the top drawer open and place the bowl in it",
    "put the bowl on top of the cabinet": "set the bowl on the top of the cabinet",
    "push the plate to the front of the stove": "slide the plate in front of the stove",
    "put the cream cheese in the bowl": "place the cream cheese into the bowl",
    "turn on the stove": "switch the stove on",
    "put the bowl on the plate": "set the bowl onto the plate",
    "put the wine bottle on the rack": "place the wine bottle in the rack",
    "put both the alphabet soup and the tomato sauce in the basket":
        "place the alphabet soup and the tomato sauce into the basket",
    "put both the cream cheese box and the butter in the basket":
        "place the cream cheese box and the butter into the basket",
    "turn on the stove and put the moka pot on it": "switch the stove on and set the moka pot on top of it",
    "put the black bowl in the bottom drawer of the cabinet and close it":
        "place the black bowl into the cabinet's bottom drawer, then shut it",
    "put the white mug on the left plate and put the yellow and white mug on the right plate":
        "set the white mug on the left plate and the yellow and white mug on the right plate",
    "pick up the book and place it in the back compartment of the caddy":
        "grab the book and put it into the caddy's back compartment",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate":
        "set the white mug on the plate and place the chocolate pudding right of the plate",
    "put both the alphabet soup and the cream cheese box in the basket":
        "place the alphabet soup and the cream cheese box into the basket",
    "put both moka pots on the stove": "set both moka pots onto the stove",
    "put the yellow and white mug in the microwave and close it":
        "place the yellow and white mug into the microwave and shut it",
}
for _item in ("alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup", "tomato sauce", "butter",
              "milk", "chocolate pudding", "orange juice"):
    PARAPHRASES[f"pick up the {_item} and place it in the basket"] = f"grab the {_item} and put it into the basket"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", nargs="+", choices=EXPERIMENTS, default=["future"])
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/fasterwam/libero/step_021700.pt"))
    p.add_argument("--model-overrides", nargs="*", default=[],
                   help="Hydra overrides for the model config, e.g. model.redirect_common_files=false")
    p.add_argument("--dataset-stats", type=Path, default=Path("checkpoints/fasterwam/libero/dataset_stats.json"))
    p.add_argument("--checkpoint-revision", default=None)
    p.add_argument("--suites", nargs="+", default=["libero_goal"])
    p.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--init-states", type=int, nargs="+", default=[0, 1], help="Initial states to collect")
    p.add_argument("--unit-init-states", type=int, nargs="+", default=[0],
                   help="Initial states that become experiment units (others serve as layout donors)")
    p.add_argument("--action-seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--heads-seeds", type=int, nargs="+", default=[0], help="Seeds for the heads experiment")
    p.add_argument("--donor-offsets", type=int, nargs="+", default=[1, 5],
                   help="Donor instructions: task (t + offset) mod n of the same suite")
    p.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 0.9, 0.7, 0.5, 0.3, 0.1])
    p.add_argument("--ko-heads", type=int, nargs="+", default=[23, 8, 2],
                   help="headko: heads of the last read layer given the still render's future K/V, one at a time")
    p.add_argument("--content-sources", nargs="+", default=["real", "gen", "x0", "gen_rt"],
                   choices=["real", "gen", "x0", "gen_rt"], help="content: future sources in the grid")
    p.add_argument("--jump-dirs", nargs="+", default=list(FIGHT), choices=sorted(SCRIPTED),
                   help="jump: directions of the unrecorded pre-move before the still render")
    p.add_argument("--jump-steps", type=int, nargs="+", default=[6, 12, 18],
                   help="jump: lengths (steps at SCRIPTED_SPEED) of the pre-move")
    p.add_argument("--depths", type=int, nargs="+", default=[0, 1, 2, 4, 6, 9])
    p.add_argument("--avg-ns", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--retime-layers", nargs="+", default=["all", "28"])
    p.add_argument("--head-layer", type=int, default=28)
    p.add_argument("--no-positions", action="store_true", help="Skip the per-position future swaps (heads)")
    p.add_argument("--no-frames", action="store_true", help="Do not save decoded frames")
    p.add_argument("--capture-seed", type=int, default=0, help="Seed of the chunk executed to record real futures")
    p.add_argument("--grip-at", type=int, nargs="+", default=[8, 16, 24],
                   help="grip: steps at which the gripper closes in the scripted future (arm still)")
    p.add_argument("--speeds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.45],
                   help="speed: command speeds of the scripted straight motions in SPEED_DIRS")
    p.add_argument("--rot-speeds", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2],
                   help="rot: rotation command rates about each axis in ROT_AXES (0 = still reference)")
    p.add_argument("--camera-split", action="store_true",
                   help="speed: also inject each motion with only one camera moving (the other from a still render)")
    p.add_argument("--pshift-cm", type=float, nargs="+", default=[-3.0, -1.5, 0.0, 1.5, 3.0],
                   help="pshift: sideways shifts (cm) of the end-effector position in the proprio input")
    p.add_argument("--camera-fight", action="store_true",
                   help="speed: also inject sideways motions whose agentview and wrist view move in opposite directions")
    p.add_argument("--body-edits", nargs="*", default=[], choices=sorted(k for k, v in EDITS.items() if v[0] == "hide"),
                   help="speed + --camera-split: also inject the still and agentview-only renders with these robot "
                        "parts hidden in the agentview")
    p.add_argument("--drive-replans", type=int, default=6,
                   help="drive: closed-loop replans with a scripted future rendered from the current state each time")
    p.add_argument("--obj-shifts", type=float, nargs="+", default=[-6.0, -3.0, 0.0, 3.0, 6.0],
                   help="objy: render-only sideways (y) offsets in cm of the object of interest in the native chunk")
    p.add_argument("--rescue-shifts", type=float, nargs="+", default=[-6.0, 0.0, 6.0],
                   help="rescue: sideways (y) moves in cm of the object of interest after the warm-up (0 = same settle)")
    p.add_argument("--rescue-replans", type=int, default=6, help="rescue: most replans that get a reach render")
    p.add_argument("--rescue-max-steps", type=int, default=300, help="rescue: closed-loop step limit per episode")
    p.add_argument("--steer-train-inits", type=int, nargs="+", default=[0, 1],
                   help="steer: unit init states whose renders give the pooled V deltas (the rest are tested)")
    p.add_argument("--steer-alphas", type=float, nargs="+", default=[-2.0, -1.0, -0.5, 0.5, 1.0, 2.0],
                   help="steer: multiples of the pooled V delta added to the still render's future V")
    p.add_argument("--mix-alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0],
                   help="mix: interpolation weights of the second motion render's future K/V")
    p.add_argument("--dream-frames", type=int, nargs="+", default=[2, 4, 8],
                   help="dream: video frames (step = frame x stride) of the executed capture chunk at which to replan")
    p.add_argument("--scrub-pairs", type=Path, default=None,
                   help="scrub: JSON {obs id: {matched, random, ...}} from scripts/experiments/analysis/scrub_select.py")
    p.add_argument("--edits", nargs="*", default=[], choices=sorted(EDITS),
                   help="Render-only scene edits: also record each real future with the scene edited (content)")
    p.add_argument("--output", type=Path, default=Path("results/future_sweep"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--num-video-frames", type=int, default=9)
    p.add_argument("--action-horizon", type=int, default=32)
    p.add_argument("--prefix-steps", type=int, default=10)
    p.add_argument("--num-steps-wait", type=int, default=30)
    p.add_argument("--advance-steps", type=int, default=0,
                   help="Run the native policy this many steps after the warm-up, so units start mid-episode")
    p.add_argument("--camera-resolution", type=int, default=256)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke-test", action="store_true",
                   help="Tiny random-weight model and synthetic observations on CPU; no scientific meaning")
    return p.parse_args(argv)


def model_rgb(adapter, observation) -> np.ndarray:
    """uint8 [H, W, 3] image exactly as the adapter builds it before normalization."""
    from wam_interp.models.fastwam.libero_adapter import _center_crop_resize, _rotate_180

    t = adapter.transforms
    names = ["agentview"] + (["wrist"] if t.num_cameras == 2 else [])
    parts = []
    for index, name in enumerate(names):
        _, height, width = (int(x) for x in t.image_meta[index]["shape"])
        parts.append(_center_crop_resize(_rotate_180(observation.cameras[name]), width=width, height=height))
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts, axis=1 if t.concat_multi_camera == "horizontal" else 0)


def object_pixels(env, resolution: int) -> dict:
    """Agentview pixel (row, col) of every LIBERO object body, as robosuite projects it (raw render frame)."""
    try:
        from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera

        inner = env.env
        sim = inner.sim
        transform = get_camera_transform_matrix(sim, "agentview", resolution, resolution)
        interest = set(getattr(inner, "obj_of_interest", []) or [])
        out = {}
        for name, body in dict(getattr(inner, "obj_body_id", {})).items():
            position = np.asarray(sim.data.body_xpos[body], dtype=np.float64)
            rc = project_points_from_world_to_camera(position[None], transform, resolution, resolution)[0]
            out[name] = {"world": position.tolist(), "raw_rc": [int(rc[0]), int(rc[1])], "of_interest": name in interest}
        return out
    except Exception as exc:  # optional metadata; never fail a run for it
        return {"_error": repr(exc)}


def donor_prompts(raw, instructions: dict, offsets) -> list[str]:
    pool = instructions.get(raw.metadata.get("suite"), [])
    if not pool:
        return []
    task = int(raw.metadata.get("task_id", 0))
    picks = [pool[(task + k) % len(pool)] for k in offsets]
    return [p for p in dict.fromkeys(picks) if p != raw.instruction]


def collect(args, adapter, runner, out_dir: Path, capture: bool):
    """Observations after the warm-up, plus (``capture``) the real future of each instruction's chunk, executed
    from the observation's exact simulator state (snapshot / restore), with the chunk computed from that observation."""
    from dataclasses import replace

    from wam_interp.evaluations.LIBERO import appearance
    from wam_interp.evaluations.LIBERO.environment import (
        LIBERO_DUMMY_ACTION, create_libero_environment, free_object_joint, initial_states_for_task,
        render_observation, reset_to_initial_state, restore_state, shift_object, snapshot_state, step_libero)
    from wam_interp.evaluations.LIBERO.runner import _get_suite
    from wam_interp.experiments.fasterwam_future import VideoSource

    obs_dir, fut_dir = out_dir / "observations", out_dir / "futures"
    obs_dir.mkdir(parents=True, exist_ok=True)
    fut_dir.mkdir(parents=True, exist_ok=True)
    instructions = kv.suite_instructions(args.suites)
    (obs_dir / "suite_instructions.json").write_text(json.dumps(instructions, indent=2))
    observations, futures, objects = [], {}, {}
    stride = (args.action_horizon) // (args.num_video_frames - 1)
    for suite_name in args.suites:
        suite = _get_suite(suite_name)
        for task_id in args.task_ids:
            task = suite.get_task(task_id)
            states = initial_states_for_task(suite, task_id)
            env = create_libero_environment(task, args.camera_resolution, 0)
            try:
                for state_index in args.init_states:
                    meta = {"suite": suite_name, "task_id": task_id, "init_state": state_index,
                            "task_name": str(task.name), "warmup_steps": args.num_steps_wait,
                            "advance_steps": args.advance_steps}

                    def settle(instruction):
                        obs = reset_to_initial_state(env, states[state_index], instruction=instruction, metadata=meta)
                        for _ in range(args.num_steps_wait):
                            obs = step_libero(env, LIBERO_DUMMY_ACTION, instruction=instruction,
                                              metadata=meta).observation
                        return obs

                    def advance(obs):
                        """Native closed loop (told the task, capture seed, replan every --prefix-steps) for
                        --advance-steps steps, so units start mid-episode. -> (observation, last gripper command,
                        (state before the last step, its command)), None if the episode ends first."""
                        every, grip = min(args.prefix_steps, args.action_horizon), LIBERO_DUMMY_ACTION[6]
                        for start in range(0, args.advance_steps, every):
                            actions = runner.run(adapter.prepare_observation(obs), seed=args.capture_seed).actions
                            commands = adapter.postprocess_actions(actions, environment="libero")
                            for command in commands[:min(every, args.advance_steps - start)]:
                                before = snapshot_state(env)
                                result = step_libero(env, command, instruction=str(task.language), metadata=meta)
                                if result.done or result.success:
                                    return None
                                obs, grip, last = result.observation, float(command[6]), (before, command)
                        return obs, grip, last

                    obs, grip, last = settle(str(task.language)), LIBERO_DUMMY_ACTION[6], None
                    if args.advance_steps:
                        moved = advance(obs)
                        if moved is None:
                            print(f"skip {suite_name}-t{task_id}-s{state_index}: episode ended during the "
                                  f"{args.advance_steps}-step advance", flush=True)
                            continue
                        obs, grip, last = moved

                    def held(commands):
                        """Scripted arm motions keep the gripper as last commanded (open after the warm-up)."""
                        commands = np.array(commands, np.float32)
                        commands[:, 6] = grip
                        return commands

                    snap = snapshot_state(env)
                    obs_id = f"{suite_name}-t{task_id}-s{state_index}"
                    kv.save_raw_observation(obs_dir / f"{obs_id}.npz", obs)
                    objects[obs_id] = object_pixels(env, args.camera_resolution)
                    observations.append((obs_id, obs))
                    if not capture or state_index not in args.unit_init_states:
                        continue

                    def execute(commands, edit=None):
                        restore_state(env, snap)
                        undo = None if edit is None else appearance.apply(env.env.sim.model._model, edit)
                        try:
                            current = obs if edit is None else render_observation(
                                env, instruction=str(task.language), metadata=meta)
                            if edit is not None:      # rendering touches solver state (0.3-0.5 mm drift, job 17441)
                                restore_state(env, snap)
                            frames, eef, quat, done_at = [model_rgb(adapter, current)], [], [], None
                            for step, command in enumerate(commands, start=1):
                                if done_at is None:
                                    result = step_libero(env, command, instruction=str(task.language),
                                                         metadata=meta)
                                    current = result.observation
                                    eef.append(np.asarray(current.state["eef_position"], np.float64))
                                    quat.append(np.asarray(current.state["eef_quaternion"], np.float64))
                                    if result.done or result.success:
                                        done_at = step
                                if step % stride == 0:
                                    frames.append(model_rgb(adapter, current))
                        finally:
                            if undo is not None:
                                undo()
                        return np.stack(frames[:args.num_video_frames]), done_at, np.stack(eef), np.stack(quat)

                    def observe_at(commands, steps):
                        """{step: observation after that many steps of ``commands`` from the unit state}, until
                        the episode ends."""
                        restore_state(env, snap)
                        seen = {}
                        for step, command in enumerate(commands[:max(steps)], start=1):
                            result = step_libero(env, command, instruction=str(task.language), metadata=meta)
                            if result.done or result.success:
                                break
                            if step in steps:
                                seen[step] = result.observation
                        restore_state(env, snap)
                        return seen

                    if last is None:
                        restore_state(env, snap)
                        again = render_observation(env, instruction=str(task.language), metadata=meta)
                    else:   # robosuite samples images inside a step, so a re-render of a moving arm differs: re-step
                        restore_state(env, last[0])
                        again = step_libero(env, last[1], instruction=str(task.language), metadata=meta).observation
                        restore_state(env, snap)
                    same = all(renders_match(again.cameras[c], obs.cameras[c]) for c in obs.cameras)
                    diag = {"restore_render_diff": max(float(np.abs(np.asarray(again.cameras[c], np.int16) -
                                                                    np.asarray(obs.cameras[c], np.int16)).mean())
                                                       for c in obs.cameras)}
                    for index, prompt in enumerate([obs.instruction, *donor_prompts(obs, instructions,
                                                                                      args.donor_offsets)]):
                        prepared = replace(adapter.prepare_observation(obs), prompt=prompt)
                        actions = runner.run(prepared, seed=args.capture_seed).actions
                        commands = adapter.postprocess_actions(actions, environment="libero")
                        frames, done_at, eef, _ = execute(commands)
                        if index == 0:
                            own = commands
                            if "dream" in args.experiment:
                                seen = observe_at(commands, [k * stride for k in args.dream_frames])
                                futures[(obs_id, "dream_obs")] = seen
                                futures[(obs_id, "dream_match")] = all(
                                    renders_match(model_rgb(adapter, o), frames[k // stride]) for k, o in seen.items())
                            frames2, _, eef2, _ = execute(commands)
                            same &= bool(np.array_equal(eef2, eef))   # restore reproduces the physics exactly
                            diag |= {"repeat_render_diff": float(np.abs(frames2.astype(np.int16) - frames).mean()),
                                     "repeat_eef_diff_m": float(np.abs(eef2 - eef).max()) if eef2.shape == eef.shape
                                     else float("inf"), "repeat_steps": [len(eef), len(eef2)]}
                        for edit in args.edits:
                            e_frames, _, e_eef, _ = execute(commands, edit)
                            futures[(obs_id, prompt, edit)] = {
                                "frames": e_frames, "physics_identical": bool(np.array_equal(e_eef, eef)),
                                "pixel_change": float(np.abs(e_frames.astype(np.int16) - frames).mean()),
                                "eef_diff_m": float(np.abs(e_eef - eef).max()) if e_eef.shape == eef.shape
                                else float("inf")}
                            np.savez_compressed(fut_dir / f"{obs_id}__p{index}__{edit}.npz", frames=e_frames,
                                                **{k: np.asarray(v) for k, v in futures[(obs_id, prompt, edit)].items()
                                                   if k != "frames"})
                        np.savez_compressed(fut_dir / f"{obs_id}__p{index}.npz", frames=frames,
                                            actions=np.asarray(actions, dtype=np.float32), prompt=np.asarray(prompt),
                                            reproduces_observation=np.asarray(same),
                                            done_at=np.asarray(-1 if done_at is None else done_at))
                        futures[(obs_id, prompt)] = {"frames": frames, "actions": np.asarray(actions, np.float32),
                                                     "reproduces_observation": same}
                    print(f"capture {obs_id}: reproduces {same} {json.dumps(diag)} edits " + json.dumps(
                        {f"{p[:12]}/{e}": {k: futures[(obs_id, p, e)][k] for k in ("eef_diff_m", "pixel_change")}
                         for (o, p, *rest) in futures if o == obs_id and rest for e in rest}), flush=True)
                    scripts = {}
                    if "scripted" in args.experiment:
                        scripts |= {n: held(scripted_commands(d, args.action_horizon)) for n, d in SCRIPTED.items()}
                    if "grip" in args.experiment:
                        scripts |= {f"grip{k}": grip_commands(k, args.action_horizon) for k in args.grip_at}
                    if "tk" in args.experiment:
                        scripts["tk_still"] = held(scripted_commands((0, 0, 0), args.action_horizon))
                    if "speed" in args.experiment:
                        scripts |= {f"{d}_v{v:g}": held(speed_commands(SCRIPTED[d], v, args.action_horizon))
                                    for d in SPEED_DIRS for v in args.speeds}
                        if args.camera_split:
                            scripts["still"] = held(speed_commands(SCRIPTED["pz"], 0.0, args.action_horizon))
                        if args.camera_fight:
                            scripts |= {f"ny_v{v:g}": held(speed_commands(SCRIPTED["ny"], v, args.action_horizon))
                                        for v in args.speeds}
                    if "late" in args.experiment:
                        scripts |= {n: held(c) for n, c in late_scripts(args.action_horizon).items()}
                    if {"steer", "mix"} & set(args.experiment):
                        scripts |= {n: held(c) for n, c in steer_scripts(args.action_horizon).items()}
                    if "rot" in args.experiment:
                        scripts |= {f"rot_{a}_v{v:g}": held(rot_commands(ROT_AXES[a], v, args.action_horizon))
                                    for a in ROT_AXES for v in args.rot_speeds}
                    if scripts:
                        for name, commands in scripts.items():
                            frames, done_at, eef, quat = execute(commands)
                            futures[(obs_id, f"scripted:{name}")] = {"frames": frames, "commands": commands, "eef": eef,
                                                                     "quat": quat}
                            np.savez_compressed(fut_dir / f"{obs_id}__scripted_{name}.npz", frames=frames,
                                                commands=commands, eef=eef, quat=quat,
                                                done_at=np.asarray(-1 if done_at is None else done_at))
                    if "speed" in args.experiment and args.camera_split:
                        add_camera_hybrids(futures, obs_id, adapter, args)
                    if "speed" in args.experiment and args.camera_fight:
                        add_camera_fight(futures, obs_id, adapter, args)
                    if "speed" in args.experiment and args.body_edits:
                        def hidden(name, edit):
                            frames, _, eef, _ = execute(scripts[name], edit)
                            return frames, eef

                        add_body_hybrids(futures, obs_id, adapter, args, hidden)
                        restore_state(env, snap)
                        futures[(obs_id, "body_pixels")] = {e: body_pixels(env, e, args.camera_resolution)
                                                            for e in args.body_edits}
                        print(f"body {obs_id}: agentview pixels (unedited, edited) "
                              f"{json.dumps(futures[(obs_id, 'body_pixels')])}", flush=True)

                    def telekinesis(direction):
                        """Arm still (zero-motion commands, gripper open); the black bowl's free joint is set along
                        ``direction`` every step (velocity zeroed, so it ignores gravity), then the scene is
                        re-rendered. Returns frames, commands and the bowl's displacement per step (m)."""
                        restore_state(env, snap)
                        sim = env.env.sim
                        (bowl,) = [o for n, o in env.env.objects_dict.items() if "bowl" in n]
                        joint = bowl.joints[-1]
                        start = np.array(sim.data.get_joint_qpos(joint), np.float64)
                        commands = held(scripted_commands((0, 0, 0), args.action_horizon))
                        frames, path = [model_rgb(adapter, obs)], []
                        for step, command in enumerate(commands, start=1):
                            step_libero(env, command, instruction=str(task.language), metadata=meta)
                            q = start.copy()
                            q[:3] += TK_DIST * step / len(commands) * np.asarray(direction, float)
                            sim.data.set_joint_qpos(joint, q)
                            sim.data.set_joint_qvel(joint, np.zeros(6))
                            sim.forward()
                            path.append(q[:3] - start[:3])
                            if step % stride == 0:
                                frames.append(model_rgb(adapter, render_observation(
                                    env, instruction=str(task.language), metadata=meta)))
                        restore_state(env, snap)
                        return np.stack(frames[:args.num_video_frames]), commands, np.stack(path)

                    def jumped(pre, commands):
                        """Unrecorded ``pre`` commands move the arm, then ``commands`` are rendered: the imagined
                        future shows the arm already displaced while frame 0 stays the unit's observation.
                        Returns frames, the rendered EEF path and the displacement made by ``pre`` (m)."""
                        restore_state(env, snap)
                        current = obs
                        for command in pre:
                            current = step_libero(env, command, instruction=str(task.language), metadata=meta).observation
                        jump = (np.asarray(current.state["eef_position"], np.float64)
                                - np.asarray(obs.state["eef_position"], np.float64))
                        frames, path = [model_rgb(adapter, obs)], []
                        for step, command in enumerate(commands, start=1):
                            current = step_libero(env, command, instruction=str(task.language), metadata=meta).observation
                            path.append(np.asarray(current.state["eef_position"], np.float64))
                            if step % stride == 0:
                                frames.append(model_rgb(adapter, current))
                        restore_state(env, snap)
                        return np.stack(frames[:args.num_video_frames]), np.stack(path), jump

                    if {"jump", "pshift", "present", "layer", "head", "headko"} & set(args.experiment):
                        still = held(speed_commands(SCRIPTED["pz"], 0.0, args.action_horizon))
                        for name, pre in jump_scripts(args).items():
                            frames, path, jump = jumped(held(pre), still)
                            futures[(obs_id, f"scripted:{name}")] = {"frames": frames, "commands": still, "eef": path,
                                                                     "jump": jump}

                    def displaced(commands, offset):
                        """The chunk executed as recorded, but each saved frame rendered with the object of interest
                        moved by ``offset`` (m); the state is restored after each render, so physics is untouched."""
                        restore_state(env, snap)
                        sim, (_, joint) = env.env.sim, free_object_joint(env)
                        frames, eef = [model_rgb(adapter, obs)], []
                        for step, command in enumerate(commands, start=1):
                            current = step_libero(env, command, instruction=str(task.language), metadata=meta).observation
                            eef.append(np.asarray(current.state["eef_position"], np.float64))
                            if step % stride == 0:
                                here = snapshot_state(env)
                                q = np.array(sim.data.get_joint_qpos(joint), np.float64)
                                q[:3] += offset
                                sim.data.set_joint_qpos(joint, q)
                                sim.forward()
                                frames.append(model_rgb(adapter, render_observation(
                                    env, instruction=str(task.language), metadata=meta)))
                                restore_state(env, here)
                        restore_state(env, snap)
                        return np.stack(frames[:args.num_video_frames]), np.stack(eef)

                    if "objy" in args.experiment:
                        for d in args.obj_shifts:             # d = 0 is rendered the same way: the paired baseline
                            offset = np.array([0.0, d / 100, 0.0])
                            frames, eef = displaced(own, offset)
                            futures[(obs_id, f"scripted:objy_{d:g}")] = {"frames": frames, "commands": own, "eef": eef,
                                                                          "object": offset}

                    if "tk" in args.experiment:
                        for name, direction in TELEKINESIS.items():
                            frames, commands, path = telekinesis(direction)
                            futures[(obs_id, f"scripted:{name}")] = {"frames": frames, "commands": commands,
                                                                     "object": path}
                            np.savez_compressed(fut_dir / f"{obs_id}__scripted_{name}.npz", frames=frames,
                                                commands=commands, object=path)
                    def drive(direction):
                        """Closed loop: at each replan the imagined future is replaced by a render of the scripted
                        motion from the current state (sigma 0.5); the policy's chunk then runs for --prefix-steps."""
                        restore_state(env, snap)
                        current, path, seed = obs, [np.asarray(obs.state["eef_position"], np.float64)], args.action_seeds[0]
                        for _ in range(args.drive_replans):
                            prepared = adapter.prepare_observation(current)
                            if direction is None:
                                actions = runner.run(prepared, seed=seed).actions
                            else:
                                here = snapshot_state(env)
                                frames = [model_rgb(adapter, current)]
                                for step, command in enumerate(scripted_commands(direction, args.action_horizon), 1):
                                    step_obs = step_libero(env, command, instruction=str(task.language),
                                                           metadata=meta).observation
                                    if step % stride == 0:
                                        frames.append(model_rgb(adapter, step_obs))
                                restore_state(env, here)
                                future = runner.encode_frames(np.stack(frames[:args.num_video_frames]))[:, :, 1:]
                                actions = runner.run(prepared, seed=seed, source=VideoSource(future_x0=future,
                                                                                             sigma=0.5)).actions
                            for command in adapter.postprocess_actions(actions, environment="libero")[:args.prefix_steps]:
                                result = step_libero(env, command, instruction=str(task.language), metadata=meta)
                                current = result.observation
                                path.append(np.asarray(current.state["eef_position"], np.float64))
                        return np.stack(path)

                    if "drive" in args.experiment:
                        drive_dir = out_dir / "drive"
                        drive_dir.mkdir(exist_ok=True)
                        np.savez_compressed(drive_dir / f"{obs_id}.npz", **{
                            f"{name}__eef": drive(DRIVE.get(name)) for name in ("native", *DRIVE)})

                    def reach_frames(current, target, grip):
                        """Render from the current state of a planar reach to ``target`` xy (None: arm still)."""
                        here, step_obs = snapshot_state(env), current
                        frames = [model_rgb(adapter, current)]
                        for step in range(1, args.action_horizon + 1):
                            move = np.zeros(3)
                            if target is not None:
                                err = target - np.asarray(step_obs.state["eef_position"], np.float64)[:2]
                                move[:2] = np.clip(REACH_GAIN * err, -SCRIPTED_SPEED, SCRIPTED_SPEED)
                            command = np.r_[move, 0, 0, 0, grip].astype(np.float32)
                            step_obs = step_libero(env, command, instruction=str(task.language), metadata=meta).observation
                            if step % stride == 0:
                                frames.append(model_rgb(adapter, step_obs))
                        restore_state(env, here)
                        return np.stack(frames[:args.num_video_frames])

                    def rescue_episode(current, arm, target):
                        """Closed loop. Arms other than native replace the imagined future (sigma 0.5) by a reach
                        render at each replan, until the EEF is within RESCUE_TOL (xy) of ``target`` (never, for
                        still) or --rescue-replans renders were used; then native to success or the step limit."""
                        seed, grip, steps, used, success = args.action_seeds[0], LIBERO_DUMMY_ACTION[6], 0, 0, False
                        eef, ran, reached = [np.asarray(current.state["eef_position"], np.float64)], [], False
                        while steps < args.rescue_max_steps:
                            prepared = adapter.prepare_observation(current)
                            far = arm == "still" or (target is not None
                                                     and np.linalg.norm(eef[-1][:2] - target) > RESCUE_TOL)
                            reached |= not far                 # once within RESCUE_TOL, renders stop for good
                            if arm != "native" and used < args.rescue_replans and far and not reached:
                                future = runner.encode_frames(reach_frames(current, target, grip))[:, :, 1:]
                                actions = runner.run(prepared, seed=seed,
                                                     source=VideoSource(future_x0=future, sigma=0.5)).actions
                                used += 1
                            else:
                                actions = runner.run(prepared, seed=seed).actions
                            for command in adapter.postprocess_actions(actions, environment="libero")[:args.prefix_steps]:
                                result = step_libero(env, command, instruction=str(task.language), metadata=meta)
                                current, steps, grip = result.observation, steps + 1, float(command[6])
                                eef.append(np.asarray(current.state["eef_position"], np.float64))
                                ran.append(np.asarray(command, np.float32))
                                if result.success or result.done or steps >= args.rescue_max_steps:
                                    break
                            if result.success or result.done:
                                success = bool(result.success)
                                break
                        return {"success": success, "steps": steps, "renders": used, "eef": np.stack(eef),
                                "commands": np.stack(ran)}

                    if "rescue" in args.experiment:
                        rescue_dir = out_dir / "rescue"
                        rescue_dir.mkdir(exist_ok=True)
                        for d in args.rescue_shifts:          # d = 0 runs the same settle, the paired baseline
                            moved = settle(str(task.language))
                            moved, record = shift_object(env, (0.0, d / 100, 0.0), instruction=str(task.language),
                                                         metadata=meta)
                            start = snapshot_state(env)
                            targets = {"native": None, "correct": np.asarray(record["after"][:2]),
                                       "wrong": np.asarray(record["before"][:2]), "still": None}
                            saved = {"object": np.asarray(record["object"]), "before": np.asarray(record["before"]),
                                     "after": np.asarray(record["after"]), "offset_cm": np.asarray(d)}
                            for arm in RESCUE_ARMS:
                                restore_state(env, start)
                                saved |= {f"{arm}__{k}": np.asarray(v)
                                          for k, v in rescue_episode(moved, arm, targets[arm]).items()}
                            np.savez_compressed(rescue_dir / f"{obs_id}__d{d:g}.npz", **saved)
                            print(f"rescue {obs_id} d={d:g}: " + json.dumps(
                                {a: [bool(saved[f"{a}__success"]), int(saved[f"{a}__steps"]), int(saved[f"{a}__renders"])]
                                 for a in RESCUE_ARMS}), flush=True)
                        restore_state(env, snap)
            finally:
                env.close()
    (out_dir / "object_pixels.json").write_text(json.dumps(objects, indent=2))
    return observations, futures, instructions


def steer_pass(args, adapter, runner, futures, unit_obs, decode, save):
    """"steer": frame-pooled future V deltas (motion render minus still render, action seed args.action_seeds[0]) of
    the --steer-train-inits scenes are added to the still render's cache of every other scene. Sources: ``lto`` =
    mean over training scenes of other tasks; ``rand`` = per layer and frame a random direction with the norm of
    ``lto``. Each unit also adds its own delta (``own``). Saves the training deltas' layer norms."""
    from wam_interp.experiments.fasterwam_future import VideoSource
    from wam_interp.experiments.future_units import future_v_delta, run_steer_unit

    names = ["still", *(f"{d}_v{STEER_SPEED:g}" for d in SPEED_DIRS)]
    moving = names[1:]
    latents = lambda obs_id: {n: runner.encode_frames(futures[(obs_id, f"scripted:{n}")]["frames"])  # noqa: E731
                              for n in names}
    train = [(i, o) for i, o in unit_obs if o.metadata.get("init_state") in args.steer_train_inits]
    test = [(i, o) for i, o in unit_obs if o.metadata.get("init_state") not in args.steer_train_inits]
    if not train or not test:
        raise SystemExit(f"steer: needs training and test scenes, got {len(train)} / {len(test)}")
    seed, deltas, task = args.action_seeds[0], {}, {}
    for obs_id, raw in train:
        prepared, lat = adapter.prepare_observation(raw), latents(obs_id)
        v = {n: runner.video(prepared, VideoSource(future_x0=lat[n][:, :, 1:], sigma=INJECT_SIGMA), action_seed=seed)
             for n in names}
        deltas[obs_id] = {n: future_v_delta(v[n]["cache"], v["still"]["cache"], v["still"]["tokens_per_frame"])
                          for n in moving}
        task[obs_id] = raw.metadata.get("task_id")
    np.savez_compressed(args.output / "arrays" / "steer_train_deltas.npz",
                        **{f"{o}__{n}": np.stack([d.norm(dim=-1).numpy() for d in by_n[n].values()])
                           for o, by_n in deltas.items() for n in moving})
    rng = np.random.default_rng(0)
    for obs_id, raw in test:
        others = [o for o in deltas if task[o] != raw.metadata.get("task_id")]
        if not others:
            raise SystemExit(f"steer: no training scene of another task for {obs_id}")
        lto = {n: {layer: sum(deltas[o][n][layer] for o in others) / len(others) for layer in deltas[others[0]][n]}
               for n in moving}
        rand = {n: {layer: _random_like(d, rng) for layer, d in by_layer.items()} for n, by_layer in lto.items()}
        prepared, lat = adapter.prepare_observation(raw), latents(obs_id)
        base_unit = {"obs_id": obs_id, "suite": raw.metadata.get("suite"), "task_id": raw.metadata.get("task_id"),
                     "init_state": raw.metadata.get("init_state"), "instruction": raw.instruction}
        for s in args.action_seeds:
            unit = {"unit_id": f"{obs_id}/a{s}", **base_unit, "action_seed": s, "steer_train_scenes": len(others)}
            t0, calls0 = time.time(), runner.calls
            result = run_steer_unit(runner, prepared, unit=unit, seed=s,
                                    scripted={n: {"latents": lat[n]} for n in names}, still_name=names[0],
                                    deltas={"lto": lto, "rand": rand}, alphas=tuple(args.steer_alphas),
                                    sigma=INJECT_SIGMA, decode=decode, prefix_steps=args.prefix_steps)
            save(unit["unit_id"], "steer", result, t0, calls0)


def _random_like(delta, rng):
    """Random directions with the norm of each row of ``delta`` [F, C]."""
    import torch

    r = torch.as_tensor(rng.standard_normal(tuple(delta.shape)), dtype=delta.dtype)
    return r / r.norm(dim=-1, keepdim=True) * delta.norm(dim=-1, keepdim=True)


def smoke_inputs(args, adapter, runner):
    observations = kv.synthetic_observations(4)
    instructions = {"synthetic": [obs.instruction for _, obs in observations]}
    rng = np.random.default_rng(0)
    futures = {}
    for obs_id, obs in observations:
        rgb = model_rgb(adapter, obs)
        for prompt in [obs.instruction, *donor_prompts(obs, instructions, args.donor_offsets)]:
            frames = np.concatenate([rgb[None], rng.integers(0, 256, (args.num_video_frames - 1, *rgb.shape),
                                                              dtype=np.uint8)])
            futures[(obs_id, prompt)] = {"frames": frames, "reproduces_observation": True,
                                         "actions": rng.uniform(-1, 1, (args.action_horizon, 7)).astype(np.float32)}
        scripts = {n: scripted_commands(d, args.action_horizon) for n, d in SCRIPTED.items()} | \
            {f"grip{k}": grip_commands(k, args.action_horizon) for k in args.grip_at} | \
            {n: scripted_commands((0, 0, 0), args.action_horizon) for n in ("tk_still", *TELEKINESIS)} | \
            {f"{d}_v{v:g}": speed_commands(SCRIPTED[d], v, args.action_horizon) for d in SPEED_DIRS for v in args.speeds} | \
            {"still": speed_commands(SCRIPTED["pz"], 0.0, args.action_horizon)} | \
            {f"ny_v{v:g}": speed_commands(SCRIPTED["ny"], v, args.action_horizon) for v in args.speeds} | \
            {n: speed_commands(SCRIPTED["pz"], 0.0, args.action_horizon) for n in jump_scripts(args)} | \
            late_scripts(args.action_horizon) | steer_scripts(args.action_horizon) | \
            {f"rot_{a}_v{v:g}": rot_commands(ROT_AXES[a], v, args.action_horizon) for a in ROT_AXES for v in args.rot_speeds}
        for name, commands in scripts.items():
            frames = np.concatenate([rgb[None], rng.integers(0, 256, (args.num_video_frames - 1, *rgb.shape),
                                                              dtype=np.uint8)])
            futures[(obs_id, f"scripted:{name}")] = {"frames": frames, "eef": np.zeros((args.action_horizon, 3)),
                                                    "quat": np.tile([0, 0, 0, 1.0], (args.action_horizon, 1)),
                                                    "commands": commands}
            if name in TELEKINESIS:
                futures[(obs_id, f"scripted:{name}")]["object"] = np.zeros((args.action_horizon, 3))
            if name.startswith("jump_"):
                futures[(obs_id, f"scripted:{name}")]["jump"] = np.zeros(3)
        if args.camera_split:
            add_camera_hybrids(futures, obs_id, adapter, args)
        if args.camera_fight:
            add_camera_fight(futures, obs_id, adapter, args)
        if args.body_edits:
            add_body_hybrids(futures, obs_id, adapter, args, lambda n, e: (
                rng.integers(0, 256, futures[(obs_id, f"scripted:{n}")]["frames"].shape, dtype=np.uint8),
                futures[(obs_id, f"scripted:{n}")]["eef"]))
            futures[(obs_id, "body_pixels")] = {e: (1, 0) for e in args.body_edits}
        stride = args.action_horizon // (args.num_video_frames - 1)
        futures[(obs_id, "dream_obs")] = {k * stride: replace(
            obs, cameras={c: np.roll(v, 5 * k, axis=1) for c, v in obs.cameras.items()},
            state={**obs.state, "eef_position": obs.state["eef_position"] + 0.01 * k}) for k in args.dream_frames}
        futures[(obs_id, "dream_match")] = True
    return observations, futures, instructions


def main(argv=None):
    args = parse_args(argv)
    if args.smoke_test:
        args.device, args.dtype = "cpu", "float32"
        args.action_horizon, args.steps, args.head_layer, args.prefix_steps = 8, 4, 4, 4
        args.depths = [d for d in args.depths if d < args.steps]
        args.retime_layers = ["all", "4"]
        args.avg_ns = [1, 2]
    experiments = set(args.experiment)
    if args.body_edits and not ("speed" in experiments and args.camera_split):
        raise SystemExit("--body-edits needs --experiment speed and --camera-split (still and agentview-only renders)")
    stride = args.action_horizon // (args.num_video_frames - 1)
    if "dream" in experiments and not all(0 < k < args.num_video_frames and k * stride <= args.action_horizon
                                          for k in args.dream_frames):
        raise SystemExit(f"--dream-frames must be future video frames 1..{args.num_video_frames - 1}")
    n_obs = len(args.suites) * len(args.task_ids) * len(args.unit_init_states)
    n_donors = len(args.donor_offsets)
    per = {"future": 10 + 7 * n_donors + (n_donors + 2) * len(args.sigmas) + len(args.depths) * (1 + 2 * n_donors)
           + 4 * len(args.avg_ns) + 9 * len(args.retime_layers) + 5 * n_donors,
           "heads": 9 + n_donors * (10 + 48 + (0 if args.no_positions else 98)),
           "axes": 40,
           "content": 5 + n_donors * (8 + 20 * sum(s != 1.0 for s in args.sigmas) + 6 * len(args.edits)),
           "frames": 13, "scripted": 1 + (len(SCRIPTED) + n_donors) * len(args.sigmas), "scrub": 7,
           "drive": (1 + len(DRIVE)) * args.drive_replans, "grip": 1 + (len(args.grip_at) + n_donors) * len(args.sigmas),
           "text": 1 + len(OOD_TEXTS), "tk": 1 + (1 + len(TELEKINESIS) + n_donors) * len(args.sigmas),
           "speed": 1 + ((1 + 2 * args.camera_split) * len(SPEED_DIRS) * len(args.speeds) + args.camera_split
                         + 3 * args.camera_fight * len(args.speeds)
                         + len(args.body_edits) * (1 + len(SPEED_DIRS) * len(args.speeds)) + n_donors) * len(args.sigmas),
           "jump": 1 + (1 + len(args.jump_dirs) * len(args.jump_steps) + n_donors) * len(args.sigmas),
           "pshift": 1 + (1 + len(PSHIFT_FUTURES)) * (1 + 2 * len(args.pshift_cm)),
           "present": 1 + 4 * (2 + len(args.jump_dirs) * len(args.jump_steps)
                               + ("speed" in experiments) * len(SPEED_DIRS) * len(args.speeds)
                               + ("late" in experiments) * (1 + len(FIGHT) * len(LATE_STEPS))),
           "late": 1 + (1 + len(FIGHT) * len(LATE_STEPS) + n_donors) * len(args.sigmas),
           "layer": 3 + (len(LAYER_FUTURES) - 1) * (2 + 2 * 8),
           "head": 2 + (len(LAYER_FUTURES) - 1) * (1 + 2 * 24), "capture": 1 + n_donors,
           "rot": 1 + (len(ROT_AXES) * len(args.rot_speeds) + n_donors) * len(args.sigmas),
           "rescue": len(args.rescue_shifts) * len(RESCUE_ARMS) * (args.rescue_max_steps // args.prefix_steps),
           "objy": 1 + (len(args.obj_shifts) + n_donors) * len(args.sigmas),
           "steer": 2 + len(SPEED_DIRS) * (2 + 3 * (len(args.steer_alphas) + 2)) + 1,
           "mix": 1 + len(steer_scripts(1)) + 2 * len(args.mix_alphas),
           "dream": 2 + len(args.dream_frames) * (1 + len(DREAM_IMAGES)),
           "headko": 1 + (1 + len(args.ko_heads)) * (1 + len(args.jump_dirs) * len(args.jump_steps)
                                                      + ("speed" in experiments) * len(SPEED_DIRS) * len(args.speeds))}
    seeds = {"future": args.action_seeds, "heads": args.heads_seeds, "axes": args.action_seeds,
             "content": args.action_seeds, "frames": args.action_seeds, "scripted": args.action_seeds,
             "scrub": args.action_seeds, "drive": args.action_seeds[:1], "grip": args.action_seeds,
             "text": args.action_seeds, "tk": args.action_seeds, "speed": args.action_seeds,
             "jump": args.action_seeds, "pshift": args.action_seeds, "present": args.action_seeds,
             "late": args.action_seeds, "layer": args.action_seeds, "head": args.action_seeds,
             "headko": args.action_seeds, "capture": args.action_seeds[:1], "rot": args.action_seeds,
             "rescue": args.action_seeds[:1], "objy": args.action_seeds,
             "steer": args.action_seeds, "mix": args.action_seeds, "dream": args.action_seeds}
    plan = {e: {"units": n_obs * len(seeds[e]), "approx_inferences_per_unit": per[e]} for e in sorted(experiments)}
    print(json.dumps({"observations": n_obs, "plan": plan,
                      "approx_total_inferences": sum(v["units"] * v["approx_inferences_per_unit"]
                                                     for v in plan.values())}, indent=2), flush=True)
    if args.dry_run:
        return

    from dataclasses import replace

    import torch

    from wam_interp.experiments.fasterwam_future import FutureRunner, VideoSource
    from wam_interp.experiments.future_units import (
        AxesPlan, FuturePlan, run_axes_unit, run_content_unit, run_dream_unit, run_frames_unit, run_future_unit,
        run_head_unit, run_headko_unit, run_heads_unit, run_layer_unit, run_mix_unit, run_present_unit,
        run_pshift_unit, run_scripted_unit, run_scrub_unit, run_steer_unit, run_text_unit)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    out = args.output
    (out / "arrays").mkdir(parents=True, exist_ok=True)
    started = time.time()
    adapter, cfg = kv.load_adapter(args)
    print(f"model loaded in {time.time() - started:.1f}s", flush=True)
    info = kv.provenance(args, adapter, cfg)
    info["stage3"] = {"experiments": sorted(experiments), "video_frame_stride_steps":
                      args.action_horizon // (args.num_video_frames - 1)}
    (out / "run_config.json").write_text(json.dumps(info, indent=2, default=kv._json_default))
    runner = FutureRunner(adapter.model, action_horizon=args.action_horizon, num_video_frames=args.num_video_frames,
                          num_inference_steps=args.steps)
    decode = lambda a: adapter.postprocess_actions(a, environment="libero")  # noqa: E731

    if args.smoke_test:
        observations, futures, instructions = smoke_inputs(args, adapter, runner)
    else:
        observations, futures, instructions = collect(args, adapter, runner, out,
                                                      capture=bool(experiments - NO_CAPTURE))
    by_id = dict(observations)
    print(f"{len(observations)} observations, {len(futures)} recorded futures", flush=True)

    rows_path = out / "rows.jsonl"
    rows_path.write_text("")
    all_rows, all_checks = [], {}

    def save(unit_id, experiment, result, t0, calls0):
        with rows_path.open("a") as f:
            for row in result.rows:
                f.write(json.dumps(row, default=kv._json_default) + "\n")
        if result.arrays:
            np.savez_compressed(out / "arrays" / f"{unit_id.replace('/', '__')}__{experiment}.npz",
                                **{k.replace("/", "__"): v for k, v in result.arrays.items()})
        all_rows.extend(result.rows)
        all_checks[f"{unit_id}/{experiment}"] = result.checks
        calls, elapsed = runner.calls - calls0, time.time() - t0
        print(f"[{unit_id} {experiment}] {calls} runs in {elapsed:.1f}s checks={result.checks}", flush=True)
        (out / "checks.json").write_text(json.dumps(all_checks, indent=2))

    future_plan = FuturePlan(sigmas=tuple(args.sigmas), depths=tuple(args.depths), avg_ns=tuple(args.avg_ns),
                             retime_layers=tuple(a if a == "all" else int(a) for a in args.retime_layers),
                             save_frames=not args.no_frames)
    unit_obs = [(i, o) for i, o in observations if o.metadata.get("init_state", 0) in args.unit_init_states]
    for index, (obs_id, raw) in enumerate(unit_obs):
        prepared = adapter.prepare_observation(raw)
        donors = donor_prompts(raw, instructions, args.donor_offsets)
        base_unit = {"obs_id": obs_id, "suite": raw.metadata.get("suite"), "task_id": raw.metadata.get("task_id"),
                     "init_state": raw.metadata.get("init_state"), "instruction": raw.instruction}
        if "future" in experiments:
            real = {}
            for prompt in [raw.instruction, *donors]:
                rec = futures.get((obs_id, prompt))
                if rec is not None:
                    real[prompt] = {"latents": runner.encode_frames(rec["frames"]), "actions": rec["actions"]}
            still = runner.encode_frames(np.repeat(model_rgb(adapter, raw)[None], args.num_video_frames, 0))[:, :, 1:]
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_future_unit(runner, prepared, unit=unit, seed=seed, donors=donors, real=real,
                                         static_future=still, plan=future_plan, decode=decode,
                                         prefix_steps=args.prefix_steps)
                if real:
                    first = runner.first_frame_latents(prepared).float().cpu()
                    own = real.get(raw.instruction)
                    if own is not None:
                        rel = float((own["latents"][:, :, :1] - first).norm() / first.norm())
                        result.checks["real_video_first_latent_rel_diff"] = rel
                    result.checks["real_future_reproduces_observation"] = all(
                        futures[(obs_id, p)]["reproduces_observation"] for p in real)
                save(unit["unit_id"], "future", result, t0, calls0)
        if "heads" in experiments:
            for seed in args.heads_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_heads_unit(runner, prepared, unit=unit, seed=seed, donors=donors,
                                        head_layer=args.head_layer, positions=not args.no_positions, decode=decode,
                                        prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "heads", result, t0, calls0)
        if "axes" in experiments:
            other_id, other_raw = unit_obs[(index + 1) % len(unit_obs)]
            layout_raw = next((o for i, o in observations if i != obs_id and i.rsplit("-s", 1)[0] ==
                               obs_id.rsplit("-s", 1)[0]), None)
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed, "proprio_donor": other_id}
                t0, calls0 = time.time(), runner.calls
                result = run_axes_unit(runner, prepared, unit=unit, seed=seed, donor=donors[0] if donors else None,
                                       other_prepared=adapter.prepare_observation(other_raw),
                                       layout_prepared=None if layout_raw is None else adapter.prepare_observation(
                                           layout_raw),
                                       paraphrase=PARAPHRASES.get(raw.instruction), plan=AxesPlan(), decode=decode,
                                       prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "axes", result, t0, calls0)
        if "frames" in experiments:
            task_of = lambda i: i.rsplit("-s", 1)[0]  # noqa: E731
            mates = sorted((o.metadata.get("init_state", 0), i, o) for i, o in observations
                           if i != obs_id and task_of(i) == task_of(obs_id))
            own = raw.metadata.get("init_state", 0)
            pick = next((m for m in mates if m[0] > own), mates[0] if mates else None)   # next start of this task
            if pick is None and args.smoke_test:
                pick = (None, *unit_obs[(index + 1) % len(unit_obs)])
            if pick is None:
                raise SystemExit(f"frames: no same-task donor for {obs_id}; add a start to --init-states")
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed, "layout_donor": pick[1]}
                t0, calls0 = time.time(), runner.calls
                result = run_frames_unit(runner, prepared, unit=unit, seed=seed,
                                         layout_prepared=adapter.prepare_observation(pick[2]), decode=decode,
                                         prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "frames", result, t0, calls0)
        if "text" in experiments:
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                save(unit["unit_id"], "text", run_text_unit(runner, prepared, unit=unit, seed=seed, texts=OOD_TEXTS,
                                                            decode=decode, prefix_steps=args.prefix_steps), t0, calls0)
        if "scrub" in experiments:
            pairs = json.loads(Path(args.scrub_pairs).read_text()) if args.scrub_pairs else {}
            pick = pairs.get(obs_id) or ({"matched": unit_obs[(index + 1) % len(unit_obs)][0],
                                          "random": unit_obs[(index + 2) % len(unit_obs)][0]} if args.smoke_test else None)
            if pick is None:
                raise SystemExit(f"scrub: {obs_id} missing from --scrub-pairs")
            donors_s = {k: adapter.prepare_observation(by_id[pick[k]]) for k in ("matched", "random")}
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed,
                        **{f"{k}_donor": pick[k] for k in ("matched", "random")},
                        **{f"{k}_path_cm": pick.get(f"{k}_cm") for k in ("matched", "random")}}
                t0, calls0 = time.time(), runner.calls
                result = run_scrub_unit(runner, prepared, unit=unit, seed=seed, donors=donors_s, decode=decode,
                                        prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "scrub", result, t0, calls0)
        if {"scripted", "grip", "tk", "speed", "jump", "late", "rot", "objy"} & experiments:
            if args.capture_seed in args.action_seeds:
                raise SystemExit("scripted: action seeds must differ from --capture-seed (no seed-matched content)")
            names = ([*SCRIPTED] if "scripted" in experiments else []) + \
                ([f"grip{k}" for k in args.grip_at] if "grip" in experiments else []) + \
                (["tk_still", *TELEKINESIS] if "tk" in experiments else []) + \
                ([f"{d}_v{v:g}" for d in SPEED_DIRS for v in args.speeds] if "speed" in experiments else []) + \
                (["still", *[f"{d}_v{v:g}@{c}" for d in SPEED_DIRS for v in args.speeds for c in CAMERAS]]
                 if "speed" in experiments and args.camera_split else []) + \
                ([f"{d}_v{v:g}{s}" for v in args.speeds for d, s in (("ny", ""), ("py", "@fight"), ("ny", "@fight"))]
                 if "speed" in experiments and args.camera_fight else []) + \
                ([*jump_scripts(args)] if "jump" in experiments else []) + \
                ([*late_scripts(args.action_horizon)] if "late" in experiments else []) + \
                ([f"rot_{a}_v{v:g}" for a in ROT_AXES for v in args.rot_speeds] if "rot" in experiments else []) + \
                ([f"objy_{d:g}" for d in args.obj_shifts] if "objy" in experiments else []) + \
                ([f"{n}~{e}" for e in args.body_edits for n in
                  ["still", *[f"{d}_v{v:g}@agent" for d in SPEED_DIRS for v in args.speeds]]] if "speed" in experiments else [])
            scripted = {n: {"latents": runner.encode_frames(futures[(obs_id, f"scripted:{n}")]["frames"]),
                            **{k: futures[(obs_id, f"scripted:{n}")][k] for k in ("commands", "object", "eef", "jump", "quat")
                               if k in futures[(obs_id, f"scripted:{n}")]}} for n in names}
            real = {p: {"latents": runner.encode_frames(futures[(obs_id, p)]["frames"]),
                        "actions": futures[(obs_id, p)]["actions"]}
                    for p in [raw.instruction, *donors] if (obs_id, p) in futures}
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_scripted_unit(runner, prepared, unit=unit, seed=seed, scripted=scripted, real=real,
                                           sigmas=tuple(args.sigmas), decode=decode, prefix_steps=args.prefix_steps)
                result.checks["real_future_reproduces_observation"] = all(
                    futures[(obs_id, p)]["reproduces_observation"] for p in real)
                for e in args.body_edits:
                    before, after = futures[(obs_id, "body_pixels")][e]
                    result.checks[f"body_hidden/{e}"] = before > 0 and after == 0
                    result.checks[f"body_physics_identical/{e}"] = all(
                        futures[(obs_id, f"scripted:{n}")]["physics_identical"] for n in names if n.endswith(f"~{e}"))
                save(unit["unit_id"], "scripted", result, t0, calls0)
        if "pshift" in experiments:
            if args.capture_seed in args.action_seeds:
                raise SystemExit("pshift: action seeds must differ from --capture-seed (no seed-matched content)")
            scripted = {n: {"latents": runner.encode_frames(futures[(obs_id, f"scripted:{n}")]["frames"])}
                        for n in PSHIFT_FUTURES}
            eef = np.asarray(raw.state["eef_position"], np.float64)
            shifted = {d: adapter.prepare_observation(replace(raw, state={
                **raw.state, "eef_position": eef + np.array([0.0, d / 100, 0.0])})).proprio for d in args.pshift_cm}
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_pshift_unit(runner, prepared, unit=unit, seed=seed, scripted=scripted, shifted=shifted,
                                         sigma=INJECT_SIGMA, decode=decode, prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "pshift", result, t0, calls0)
        if "present" in experiments:
            if args.capture_seed in args.action_seeds:
                raise SystemExit("present: action seeds must differ from --capture-seed (no seed-matched content)")
            names = [*jump_scripts(args)] + ([f"{d}_v{v:g}" for d in SPEED_DIRS for v in args.speeds]
                                             if "speed" in experiments else []) + \
                ([*late_scripts(args.action_horizon)] if "late" in experiments else [])
            scripted = {n: {"latents": runner.encode_frames(futures[(obs_id, f"scripted:{n}")]["frames"])}
                        for n in names}
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_present_unit(runner, prepared, unit=unit, seed=seed, scripted=scripted, sigma=INJECT_SIGMA,
                                          decode=decode, prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "present", result, t0, calls0)
        if "layer" in experiments:
            if args.capture_seed in args.action_seeds:
                raise SystemExit("layer: action seeds must differ from --capture-seed (no seed-matched content)")
            scripted = {n: {"latents": runner.encode_frames(futures[(obs_id, f"scripted:{n}")]["frames"])}
                        for n in LAYER_FUTURES}
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_layer_unit(runner, prepared, unit=unit, seed=seed, scripted=scripted,
                                        base_name=LAYER_FUTURES[0], sigma=INJECT_SIGMA, decode=decode,
                                        prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "layer", result, t0, calls0)
        if "head" in experiments:
            if args.capture_seed in args.action_seeds:
                raise SystemExit("head: action seeds must differ from --capture-seed (no seed-matched content)")
            scripted = {n: {"latents": runner.encode_frames(futures[(obs_id, f"scripted:{n}")]["frames"])}
                        for n in LAYER_FUTURES}
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_head_unit(runner, prepared, unit=unit, seed=seed, scripted=scripted,
                                       base_name=LAYER_FUTURES[0], layer=runner.condition_layers[-1],
                                       sigma=INJECT_SIGMA, decode=decode, prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "head", result, t0, calls0)
        if "headko" in experiments:
            if args.capture_seed in args.action_seeds:
                raise SystemExit("headko: action seeds must differ from --capture-seed (no seed-matched content)")
            names = [*jump_scripts(args)] + ([f"{d}_v{v:g}" for d in SPEED_DIRS for v in args.speeds]
                                             if "speed" in experiments else [])
            scripted = {n: {"latents": runner.encode_frames(futures[(obs_id, f"scripted:{n}")]["frames"])}
                        for n in names}
            if max(args.ko_heads) >= runner.num_heads:
                raise SystemExit(f"--ko-heads {args.ko_heads}: the model has {runner.num_heads} heads")
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_headko_unit(runner, prepared, unit=unit, seed=seed, scripted=scripted, still_name="jump_0",
                                         layer=runner.condition_layers[-1], heads=args.ko_heads, sigma=INJECT_SIGMA,
                                         decode=decode, prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "headko", result, t0, calls0)
        if "mix" in experiments:
            if args.capture_seed in args.action_seeds:
                raise SystemExit("mix: action seeds must differ from --capture-seed (no seed-matched content)")
            scripted = {n: {"latents": runner.encode_frames(futures[(obs_id, f"scripted:{n}")]["frames"])}
                        for n in steer_scripts(1)}
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_mix_unit(runner, prepared, unit=unit, seed=seed, scripted=scripted,
                                      ends=tuple(f"{d}_v{STEER_SPEED:g}" for d in SPEED_DIRS),
                                      alphas=tuple(args.mix_alphas), sigma=INJECT_SIGMA, decode=decode,
                                      prefix_steps=args.prefix_steps)
                save(unit["unit_id"], "mix", result, t0, calls0)
        if "dream" in experiments:
            real = futures[(obs_id, raw.instruction)]["frames"]      # executed capture chunk: [F, H, W, 3]
            seen = {"dream": runner.decode(runner.generate_video(prepared, seed=args.capture_seed)),
                    "other": runner.decode(runner.generate_video(prepared, seed=args.capture_seed + DREAM_OTHER)),
                    "recon": runner.decode(runner.encode_frames(real))}
            for step, obs_k in futures[(obs_id, "dream_obs")].items():
                present = model_rgb(adapter, obs_k)
                images = {"present": present, "frozen": real[0], "frozen_vae": seen["recon"][0],
                          **{n: f[step // stride] for n, f in seen.items()},
                          **{f"dream@{c}": camera_hybrid(adapter, seen["dream"][step // stride][None], present[None],
                                                         c)[0] for c in CAMERAS}}
                assert list(images) == ["present", *DREAM_IMAGES]
                for seed in args.action_seeds:
                    unit = {"unit_id": f"{obs_id}/k{step}/a{seed}", **base_unit, "action_seed": seed,
                            "dream_step": step}
                    t0, calls0 = time.time(), runner.calls
                    result = run_dream_unit(runner, adapter.prepare_observation(obs_k), unit=unit, seed=seed,
                                            images=images, decode=decode, prefix_steps=args.prefix_steps)
                    result.checks["dream_obs_matches_capture"] = futures[(obs_id, "dream_match")]
                    save(unit["unit_id"], "dream", result, t0, calls0)
        if "capture" in experiments:      # latents of the real futures of each instruction from this state + its x0
            arrays = {}
            for index, p in enumerate([raw.instruction, *donors]):
                x0 = runner.video(replace(prepared, prompt=p), VideoSource(), action_seed=args.action_seeds[0],
                                  want_x0=True)["x0"]
                real = runner.encode_frames(futures[(obs_id, p)]["frames"])[0]
                arrays |= {f"p{index}/real": real.float().cpu().numpy(), f"p{index}/x0": x0[0].float().cpu().numpy(),
                           f"p{index}/task": np.asarray(
                               instructions[raw.metadata["suite"]].index(p))}
            np.savez_compressed(out / "arrays" / f"{obs_id}__capture.npz",
                                **{k.replace("/", "__"): v.astype(np.float16) if v.dtype.kind == "f" else v
                                   for k, v in arrays.items()})
        if "content" in experiments:
            if args.capture_seed in args.action_seeds:
                raise SystemExit("content: action seeds must differ from --capture-seed (no seed-matched content)")
            real = {p: runner.encode_frames(futures[(obs_id, p)]["frames"]) for p in [raw.instruction, *donors]
                    if (obs_id, p) in futures}
            edited = {(p, e): runner.encode_frames(futures[(obs_id, p, e)]["frames"]) for p in real for e in args.edits}
            first = runner.first_frame_latents(prepared).float().cpu()
            plan_c = content_plan(args)
            for seed in args.action_seeds:
                unit = {"unit_id": f"{obs_id}/a{seed}", **base_unit, "action_seed": seed}
                t0, calls0 = time.time(), runner.calls
                result = run_content_unit(runner, prepared, unit=unit, seed=seed, donors=donors, real=real,
                                          edited=edited, plan=plan_c, decode=decode, prefix_steps=args.prefix_steps)
                for (p, e) in edited:
                    rec = futures[(obs_id, p, e)]
                    result.checks[f"edit_physics_identical/{e}"] = result.checks.get(
                        f"edit_physics_identical/{e}", True) and rec["physics_identical"]
                    result.checks[f"edit_changes_image/{e}"] = result.checks.get(
                        f"edit_changes_image/{e}", True) and rec["pixel_change"] > 1.0
                result.checks["real_future_reproduces_observation"] = all(
                    futures[(obs_id, p)]["reproduces_observation"] for p in real)
                result.checks["real_first_latent_rel_diff"] = max(
                    float((r[:, :, :1] - first).norm() / first.norm()) for r in real.values())
                save(unit["unit_id"], "content", result, t0, calls0)
                failed = [k for k, v in result.checks.items() if v is False]
                if failed:
                    raise SystemExit(f"content {unit['unit_id']}: failed checks {failed} (pre-registered stop)")
    if "steer" in experiments:
        steer_pass(args, adapter, runner, futures, unit_obs, decode, save)
    del by_id

    failed = {u: [k for k, v in c.items() if v is False] for u, c in all_checks.items()
              if any(v is False for v in c.values())}
    from wam_interp.experiments.fasterwam_kv import summarize

    keys = ["experiment", "condition"]
    summary = {"checks_failed": failed, "units": len(all_checks), "runs": runner.calls,
               "wall_seconds": time.time() - started,
               "plans": {"future": asdict(future_plan), "axes": asdict(AxesPlan()),
                         "content": asdict(content_plan(args))}}
    for metric in ("mean_step_l2", "prefix_mean_step_l2", "steer", "prefix_steer", "target_mean_step_l2",
                   "pos_speed"):
        summary[metric] = summarize(all_rows, keys, metric)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=kv._json_default))
    kv.write_csv(out / "rows.csv", all_rows)
    print(json.dumps({"checks_failed": failed, "units": len(all_checks), "runs": runner.calls,
                      "wall_seconds": round(summary["wall_seconds"], 1)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
