"""TM1 (tasks/corr2.md): does LingBot-VA read when the scripted future gets there, or only how far it goes?

Per E7 ID start and action seed, LingBot-VA's first chunk (12 controls, open loop) under three clips of the same
scripted run that all end on its step-12 frame (same distance shown) but arrive at different times:
"" normal (frames at steps 0-12), "_early" (steps 0, 2, ..., 12, then held: there by frame 6) and "_late" (held at
step 0, then 2, 4, ..., 12 from frame 7: starts moving at frame 7), for each pair label; plus native. Records the
end-effector shift along the pair axis after every control step. Everything else is LB1's (scripts/lb_scripted.py).
Writes OUT/rows.json and OUT/<start>/seed_<k>.npz; read with tm_read.py.

    python scripts/tm_scripted.py --checkpoint checkpoints/lingbot --output-dir results/tm1 [--tasks ...] [--check]
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from lb_scripted import CAMERA_RESOLUTION, STEPS, VIDEO_SEED, Start, load_adapter, predict
from sem1_scripted_edits import timing

TIMING = timing(STEPS)


def frames(rgb, suffix):
    """{camera: [13, H, W, 3]} control steps 0-12 of a scripted run -> the timing variant; frame 0 is unchanged."""
    return {cam: clip[TIMING[suffix]] for cam, clip in rgb.items()}


def run_start(adapter, protocol, start, folder, repeat_native=False):
    import e7_scripted_future as E7

    labels = list(protocol["pairs"][str(start["base_task"])])
    row = {key: start[key] for key in ("unit", "base_task", "task_id")}
    row.update(task=start["task"].name, instruction=start["task"].language, labels=labels, approach={})
    references = E7.scripted_references(protocol, start, row)
    if references is None:
        return row
    folder.mkdir(parents=True, exist_ok=True)
    _, axis = E7.object_axis(references[labels[0]], labels)
    rgb = {lab: {c: ref.arrays[c][STEPS] for c in ("agentview", "wrist")} for lab, ref in references.items()}
    row["scripted_axis_m"] = {lab: ((ref.arrays["eef_position"][STEPS, :2] - ref.arrays["eef_position"][0, :2])
                                    @ axis).tolist() for lab, ref in references.items()}
    env = Start(protocol, start)
    try:
        obs = env.reset()
        for lab, ref in references.items():
            for cam in ("agentview", "wrist"):
                if not np.array_equal(rgb[lab][cam][0], obs.cameras[cam]):
                    raise RuntimeError(f"Scripted run for {lab} starts from a different {cam} image")
            if not np.array_equal(ref.arrays["eef_position"][0], obs.state["eef_position"]):
                raise RuntimeError(f"Scripted run for {lab} starts from a different end-effector position")
        row["seeds"], row["seconds_per_prediction"] = {}, []
        for seed in protocol["action_seeds"]:
            plans = {}
            for name, clip in [("native", None)] + [(lab + s, frames(rgb[lab], s)) for lab in labels for s in TIMING]:
                tic = perf_counter()
                plans[name] = predict(adapter, obs, clip, seed)
                row["seconds_per_prediction"].append(perf_counter() - tic)
            if repeat_native and not np.array_equal(predict(adapter, obs, None, seed), plans["native"]):
                raise RuntimeError("Native prediction is not reproducible")
            runs = {name: env.rollout(plan) for name, plan in plans.items()}
            if any(end != "fixed_horizon" or len(eef) != 13 for eef, end in runs.values()):
                raise RuntimeError("A rollout ended before 12 steps")
            row["seeds"][str(seed)] = {
                "axis_m": {n: ((eef[:, :2] - eef[0, :2]) @ axis).tolist() for n, (eef, _) in runs.items()},
                "endpoint_m": {n: eef[-1].tolist() for n, (eef, _) in runs.items()}}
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
    report = {"experiment": "TM1 LingBot-VA under timing-shifted scripted futures", "protocol": protocol,
              "camera_resolution": CAMERA_RESOLUTION, "video_seed": VIDEO_SEED, "timing": TIMING,
              "checkpoint": str(args.checkpoint), "source": "source_sha256.txt",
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
            print("CHECK", json.dumps({"scripted_axis_m": row["scripted_axis_m"], "seeds": row["seeds"],
                                       "mean_seconds_per_prediction": float(np.mean(row["seconds_per_prediction"]))}))
            return
    report["completed"] = True
    path.write_text(json.dumps(report, indent=1))
    used = [row for row in report["rows"] if "rejected" not in row]
    print(f"RESULT {len(used)}/{len(report['rows'])} starts used {path}", flush=True)


if __name__ == "__main__":
    main()
