"""LB1 (tasks/corr2.md): LingBot-VA's first chunk under E7's scripted futures, with SEM1/SEM2a's edits.

Per E7 ID start and action seed, LingBot-VA predicts its first chunk (12 controls) from the start, and the 12
controls run from that state, under: its own imagined video (native); E7's scripted approach to each pair object
(label A, B) at LingBot's native video time (frames at control steps 0-12, one per step, as its first chunk
imagines them); that clip at half speed (frames at steps 0, 0, 1, 1, ..., 6: half as far in the same time,
"_slow"); dimmed (frames 1-12 x 0.5, "_dim"); and SEM2a's crossing: the observation dimmed with the normal clip
("_odim") or the dimmed clip ("_odim_dim"), plus native_odim. The clip replaces the clean video input of the
chunk's terminal video write, so every layer's predicted K/V comes from it (clip_cache.lingbot_clip). Starts,
scripted runs, pairs and the measure are E7's (scripts/e7_scripted_future.py), rendered at LingBot's 128 px.
Writes OUT/rows.json and OUT/<start>/seed_<k>.npz; read with lb_read.py. --check runs the first start with a
repeated native prediction (determinism) and prints the timing.

    python scripts/lb_scripted.py --checkpoint checkpoints/lingbot --output-dir results/lb1
"""

import argparse
import json
import random
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from sem1_scripted_edits import half

CAMERA_RESOLUTION = 128  # LingBot-VA's LIBERO eval renders 128 px (corr2_capture.py PROTOCOL)
VIDEO_SEED = 42  # CORR2's LingBot-VA seed; the action seeds are E7's
STEPS = list(range(13))  # LingBot-VA's first chunk imagines frames at control steps 0-12 and executes 12
SLOW = [s // 2 for s in STEPS]  # the same scripted run, half as far in the same time


def frames(rgb, suffix):
    """{camera: [13, H, W, 3] uint8} control steps 0-12 of a scripted run -> the clip variant named by suffix.

    "": as rendered; "_slow": half speed; "_dim": frames 1-12 at half intensity; "_odim": frame 0 (the dimmed
    observation) at half intensity, the future as rendered; "_odim_dim": every frame at half intensity. Frame 0 is
    the policy's observation under that cell.
    """
    out = {}
    for cam, clip in rgb.items():
        clip = clip[SLOW] if suffix == "_slow" else clip.copy()
        if suffix in ("_dim", "_odim_dim"):
            clip[1:] = half(clip[1:])
        if suffix in ("_odim", "_odim_dim"):
            clip[0] = half(clip[0])
        out[cam] = clip
    return out


CLIPS = ("", "_slow", "_dim", "_odim", "_odim_dim")


def load_adapter(checkpoint):
    from wam_interp.models.lingbot_va.libero_adapter import LingBotVALiberoAdapter
    from wam_interp.models.lingbot_va.loader import load_lingbot_va

    return LingBotVALiberoAdapter(load_lingbot_va(checkpoint_dir=checkpoint))


class Start:
    """LingBot-VA's environment at one E7 start: reset and E7's warm-up, as run_reference does."""

    def __init__(self, protocol, start):
        from wam_interp.evaluations.LIBERO.environment import create_libero_environment

        self.pilot, self.start = protocol["pilot"], start
        self.env = create_libero_environment(start["task"], CAMERA_RESOLUTION, self.pilot["environment_seed"])

    def reset(self):
        from wam_interp.evaluations.LIBERO.environment import (LIBERO_DUMMY_ACTION, reset_to_initial_state,
                                                               step_libero)

        seed = self.pilot["environment_seed"]
        random.seed(seed)
        np.random.seed(seed)
        task = self.start["task"]
        obs = reset_to_initial_state(self.env, self.start["states"][self.start["index"]], instruction=task.language,
                                     metadata={})
        for _ in range(self.pilot["warmup_steps"]):
            result = step_libero(self.env, LIBERO_DUMMY_ACTION, instruction=task.language, metadata={})
            if result.done or result.success:
                raise RuntimeError("Warmup terminated")
            obs = result.observation
        return obs

    def rollout(self, commands):
        """Run the controls from the start -> (end-effector positions [n + 1, 3], termination)."""
        from wam_interp.evaluations.LIBERO.environment import step_libero

        obs = self.reset()
        eef, end = [obs.state["eef_position"].copy()], "fixed_horizon"
        for command in commands:
            result = step_libero(self.env, command, instruction=self.start["task"].language, metadata={})
            eef.append(result.observation.state["eef_position"].copy())
            if result.done or result.success:
                end = "success" if result.success else "done"
                break
        return np.stack(eef), end

    def close(self):
        self.env.close()


def predict(adapter, obs, clip, action_seed):
    """LingBot-VA's first-chunk controls [12, 7] from obs; clip ({camera: [13, H, W, 3]}, frame 0 = obs) replaces
    the imagined video when given."""
    import torch
    from wam_interp.experiments.clip_cache import lingbot_clip
    from wam_interp.types import InferenceRequest

    adapter.begin_episode(obs)
    request = InferenceRequest(adapter.prepare_observation(obs), action_horizon=adapter.action_horizon,
                               **dict(adapter.inference_defaults(), seed=VIDEO_SEED))
    context = nullcontext()
    if clip is not None:
        video = [adapter.prepare_observation(replace(obs, cameras={c: v[t] for c, v in clip.items()})).image
                 for t in STEPS]
        context = lingbot_clip(SimpleNamespace(owner=adapter.model), request, video)
    with context:
        result = adapter.predict_action(request, action_seed=action_seed)
    commands = torch.as_tensor(adapter.postprocess_actions(result.actions)).float().cpu().numpy()
    if commands.shape != (12, 7) or not np.isfinite(commands).all():
        raise RuntimeError(f"Unexpected first-chunk controls {commands.shape}")
    return commands


def dim_obs(obs):
    return replace(obs, cameras={c: half(v) for c, v in obs.cameras.items()})


def run_start(adapter, protocol, start, folder, repeat_native=False):
    import e7_scripted_future as E7

    labels = list(protocol["pairs"][str(start["base_task"])])
    row = {key: start[key] for key in ("unit", "base_task", "task_id")}
    row.update(task=start["task"].name, instruction=start["task"].language, labels=labels, approach={})
    references = E7.scripted_references(protocol, start, row)  # renders at protocol["pilot"]["camera_resolution"]
    if references is None:
        return row
    folder.mkdir(parents=True, exist_ok=True)
    _, axis = E7.object_axis(references[labels[0]], labels)
    rgb = {lab: {c: ref.arrays[c][STEPS] for c in ("agentview", "wrist")} for lab, ref in references.items()}
    row["scripted_shift_m"] = {lab: float(np.dot(ref.arrays["eef_position"][STEPS[-1], :2]
                                                 - ref.arrays["eef_position"][0, :2], axis))
                               for lab, ref in references.items()}
    env = Start(protocol, start)
    try:
        obs = env.reset()
        for lab, ref in references.items():
            for cam in ("agentview", "wrist"):
                if not np.array_equal(rgb[lab][cam][0], obs.cameras[cam]):
                    raise RuntimeError(f"Scripted run for {lab} starts from a different {cam} image")
            if not np.array_equal(ref.arrays["eef_position"][0], obs.state["eef_position"]):
                raise RuntimeError(f"Scripted run for {lab} starts from a different end-effector position")
        dark = dim_obs(obs)
        row["seeds"], row["seconds_per_prediction"] = {}, []
        for seed in protocol["action_seeds"]:
            plans = {}
            for name, present, clip in [("native", obs, None), ("native_odim", dark, None)] + [
                    (lab + s, dark if "_odim" in s else obs, frames(rgb[lab], s)) for lab in labels for s in CLIPS]:
                tic = perf_counter()
                plans[name] = predict(adapter, present, clip, seed)
                row["seconds_per_prediction"].append(perf_counter() - tic)
            if repeat_native and not np.array_equal(predict(adapter, obs, None, seed), plans["native"]):
                raise RuntimeError("Native prediction is not reproducible")
            runs = {name: env.rollout(plan) for name, plan in plans.items()}
            row["seeds"][str(seed)] = {
                "axis_shift_m": {n: float(np.dot(eef[-1, :2] - eef[0, :2], axis)) for n, (eef, _) in runs.items()},
                "endpoint_m": {n: eef[-1].tolist() for n, (eef, _) in runs.items()},
                "termination": {n: end for n, (_, end) in runs.items()}}
            np.savez_compressed(folder / f"seed_{seed}.npz", **{f"{n}_eef": eef for n, (eef, _) in runs.items()},
                                **{f"{n}_actions": plan for n, plan in plans.items()})
    finally:
        env.close()
    return row


def main():
    import e7_scripted_future as E7
    from wam_interp.evaluations.provenance import package_versions

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, default=Path("configs/experiments/e7_scripted_future.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs="+", help="only these base tasks (split a run across jobs)")
    parser.add_argument("--check", action="store_true", help="first start only, with a repeated native prediction")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    protocol["pilot"]["camera_resolution"] = CAMERA_RESOLUTION

    adapter = load_adapter(args.checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"experiment": "LB1 LingBot-VA under E7's scripted futures", "protocol": protocol,
              "camera_resolution": CAMERA_RESOLUTION, "video_seed": VIDEO_SEED, "steps": STEPS,
              "checkpoint": str(args.checkpoint), "source": "source_sha256.txt",  # the job's copy has no .git
              "package_versions": package_versions(), "started": datetime.now(timezone.utc).isoformat(),
              "completed": False, "rows": []}
    path = args.output_dir / "rows.json"
    began = perf_counter()
    for start in E7.id_starts(protocol["id_states"]):
        if args.tasks and start["base_task"] not in args.tasks:
            continue
        tic = perf_counter()
        row = run_start(adapter, protocol, start, args.output_dir / start["unit"], repeat_native=args.check)
        row["seconds"] = perf_counter() - tic
        report["rows"].append(row)
        report["duration_seconds"] = perf_counter() - began
        path.write_text(json.dumps(report, indent=1))
        print(json.dumps({k: row[k] for k in ("unit", "rejected", "seconds") if k in row}), flush=True)
        if args.check and "rejected" not in row:
            print("CHECK", json.dumps({"scripted_shift_m": row["scripted_shift_m"], "seeds": row["seeds"],
                                       "mean_seconds_per_prediction": float(np.mean(row["seconds_per_prediction"]))}))
            return
    report["completed"] = True
    path.write_text(json.dumps(report, indent=1))
    used = [row for row in report["rows"] if "rejected" not in row]
    print(f"RESULT {len(used)}/{len(report['rows'])} starts used {path}", flush=True)


if __name__ == "__main__":
    main()
