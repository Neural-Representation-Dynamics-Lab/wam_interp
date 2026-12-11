"""SEM1 (tasks/corr2.md): Fast-WAM IDM under E7's scripted futures, slowed down or dimmed.

Per start and action seed, one 32-control chunk from the same restored state under: the native future; E7's
scripted approaches to the pair's first and second object (A, B); the same approaches at half speed (frames at
control steps 0, 2, ..., 16 instead of 0, 4, ..., 32); and dimmed (frames 1-8 x 0.5, frame 0 unchanged). Starts,
checks and the measure are E7's (scripts/e7_scripted_future.py), on its ID starts. Writes OUT/rows.json and
OUT/<start>/seed_<k>.npz; read with sem1_read.py.

    python scripts/sem1_scripted_edits.py --output-dir results/sem1 \
        --checkpoint checkpoints/fastwam/libero_optional_idm_2cam224.pt \
        --dataset-stats checkpoints/fastwam/libero_optional_idm_2cam224_dataset_stats.json
"""

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np


def dim(clip):
    """[9, H, W, 3] uint8 -> the same clip with frames 1-8 at half intensity; frame 0 is the observation."""
    out = clip.copy()
    out[1:] = np.round(clip[1:] * 0.5).astype(np.uint8)
    return out


def clips(references, frame_steps):
    """{name: clip} for each pair label: E7's clip, the half-speed clip and the dimmed clip."""
    from wam_interp.experiments.simulator_video import paired_camera_clip

    half = [s // 2 for s in frame_steps]  # the same scripted run, half as far in the same time
    out = {}
    for label, ref in references.items():
        out[label] = ref.clip
        out[f"{label}_slow"] = paired_camera_clip(ref.arrays["agentview"][half], ref.arrays["wrist"][half])
        out[f"{label}_dim"] = dim(ref.clip)
    return out


def load_adapter(args, protocol):
    """E7's adapter, with the Wan T5 / VAE as the original .pth files (fastwam_idm.sh stages them from HF)."""
    from wam_interp.models.fastwam.libero_adapter import FastWAMLiberoAdapter
    from wam_interp.models.fastwam.loader import compose_fastwam_config, load_fastwam

    pilot = protocol["pilot"]
    cfg = compose_fastwam_config("libero_optional_idm_2cam224_1e-4", pilot["repository_root"],
                                 overrides=["model.redirect_common_files=false"])
    model = load_fastwam(cfg, str(args.checkpoint), device=pilot["device"], dtype=pilot["precision"])
    return FastWAMLiberoAdapter(model, data_config=cfg.data.train, dataset_stats=str(args.dataset_stats))


def run_start(adapter, protocol, args, start, folder):
    import e7_scripted_future as E7
    from wam_interp.evaluations.LIBERO.environment import (create_libero_environment, reset_to_initial_state,
                                                           step_libero)
    from wam_interp.experiments.fastwam_session import _array
    from wam_interp.experiments.libero_pilot import LiberoPilot, validate_config
    from wam_interp.experiments.simulator_video import encode_reference_video

    labels = list(protocol["pairs"][str(start["base_task"])])
    row = {key: start[key] for key in ("unit", "base_task", "task_id")}
    row.update(task=start["task"].name, instruction=start["task"].language, labels=labels, approach={})
    references = E7.scripted_references(protocol, start, row)
    if references is None:
        return row
    folder.mkdir(parents=True, exist_ok=True)
    config = {**protocol["pilot"], "checkpoint": str(args.checkpoint), "statistics": str(args.dataset_stats),
              "task_id": start["task_id"], "initial_state_index": start["index"],
              "action_seed": protocol["action_seeds"][0]}
    validate_config(config)
    pilot = LiberoPilot(config, adapter, task=start["task"], initial_state=start["states"][start["index"]],
                        create_env=create_libero_environment, reset_env=reset_to_initial_state, step_env=step_libero)
    try:
        observed = E7.check_start(pilot, references, adapter.model)
        _, axis = E7.object_axis(references[labels[0]], labels)
        videos = clips(references, protocol["pilot"]["frame_steps"])
        native_request = pilot.request
        row["seeds"] = {}
        for seed in protocol["action_seeds"]:
            pilot.request = pilot.session.request = replace(native_request, seed=seed)
            pilot.config["action_seed"] = seed
            _, captured, _ = pilot.infer()
            anchor = _array(captured["used"])
            runs = {"native": E7.branch(pilot, None, anchor)}
            if not np.array_equal(runs["native"][0].future, anchor):
                raise RuntimeError("Native branch differs from the native inference")
            for name, clip in videos.items():
                encoded, _ = encode_reference_video(adapter.model, clip, observed, anchor)
                runs[name] = E7.branch(pilot, encoded["future"], anchor)
            row["seeds"][str(seed)] = {
                "axis_shift_m": {n: float(np.dot(eef[-1, :2] - eef[0, :2], axis)) for n, (_, eef) in runs.items()},
                "endpoint_m": {n: eef[-1].tolist() for n, (_, eef) in runs.items()},
                "termination": {n: r.metadata["rollout"]["termination"] for n, (r, _) in runs.items()}}
            np.savez_compressed(folder / f"seed_{seed}.npz", **{f"{n}_eef": eef for n, (_, eef) in runs.items()},
                                **{f"{n}_actions": r.actions for n, (r, _) in runs.items()})
    finally:
        pilot.close()
    return row


def main():
    import e7_scripted_future as E7
    from wam_interp.evaluations.provenance import package_versions

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, default=Path("configs/experiments/e7_scripted_future.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())

    adapter = load_adapter(args, protocol)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"experiment": "SEM1 slowed and dimmed scripted futures", "protocol": protocol,
              "checkpoint": str(args.checkpoint), "source": "source_sha256.txt",  # the job's copy has no .git
              "package_versions": package_versions(), "started": datetime.now(timezone.utc).isoformat(),
              "completed": False, "rows": []}
    path = args.output_dir / "rows.json"
    began = perf_counter()
    for start in E7.id_starts(protocol["id_states"]):
        tic = perf_counter()
        row = run_start(adapter, protocol, args, start, args.output_dir / start["unit"])
        row["seconds"] = perf_counter() - tic
        report["rows"].append(row)
        report["duration_seconds"] = perf_counter() - began
        path.write_text(json.dumps(report, indent=1))
        print(json.dumps({k: row[k] for k in ("unit", "rejected") if k in row}), flush=True)
    report["completed"] = True
    path.write_text(json.dumps(report, indent=1))
    used = [row for row in report["rows"] if "rejected" not in row]
    print(f"RESULT {len(used)}/{len(report['rows'])} starts used {path}", flush=True)


if __name__ == "__main__":
    main()
