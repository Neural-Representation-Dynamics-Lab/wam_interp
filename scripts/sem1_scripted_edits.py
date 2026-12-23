"""SEM1 (tasks/corr2.md): Fast-WAM IDM under E7's scripted futures, slowed down or dimmed.

Per start and action seed, one 32-control chunk from the same restored state under: the native future; E7's
scripted approaches to the pair's first and second object (A, B); the same approaches at half speed (frames at
control steps 0, 2, ..., 16 instead of 0, 4, ..., 32); and dimmed (frames 1-8 x 0.5, frame 0 unchanged). Starts,
checks and the measure are E7's (scripts/e7_scripted_future.py), on its ID starts. Writes OUT/rows.json and
OUT/<start>/seed_<k>.npz; read with sem1_read.py.

--sem2a (SEM2a, tasks/corr2.md) drops the half-speed clips and also runs every chunk under a dimmed observation (the policy's image x 0.5): native
("native_odim"), the normal clip ("<label>_odim") and the dimmed clip ("<label>_odim_dim"), each with frame 0 = the
dimmed observation; and saves each clip's encoded future (<name>_future). Read with sem2a_read.py.

--sem2b (SEM2b, tasks/corr2.md) also drops the half-speed clips and replays each scripted run with render-only edits
(src/experiments/simulator_edits.py): the target (T) or other (O) pair object removed, or the arm (a) or an equal-area
scene patch (c) tinted. Per label and edit x: <label>_O0F1x (edited future), _O1F0x (edited present, fresh anchor),
_O1F1x (both), plus native_<present> under each edited present. Saves edit sizes per start (edits.json). Read with
sem2b_read.py.

--timing (TM2, tasks/corr2.md) drops the half-speed and dimmed clips and runs TM1's timing clips of each scripted run
(timing(): normal, "_early" there by the middle frame, "_late" moving from the frame after it; all end on the last
frame), and records the end-effector shift along the pair axis after every control step (axis_m). Read with tm_read.py.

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


def half(rgb):
    """uint8 image(s) at half intensity, rounded."""
    return np.round(rgb * 0.5).astype(np.uint8)


def timing(steps):
    """Frame indices into a scripted run for TM1/TM2's clips; all start at steps[0] and end on steps[-1]."""
    last = steps[-1]
    return {"": list(steps), "_early": [min(2 * s, last) for s in steps], "_late": [max(0, 2 * s - last) for s in steps]}


def dim(clip):
    """[9, H, W, 3] uint8 -> the same clip with frames 1-8 at half intensity; frame 0 is the observation."""
    out = clip.copy()
    out[1:] = half(clip[1:])
    return out


def model_image(model, rgb):
    """[H, W, 3] uint8 -> [1, 3, H, W] in [-1, 1], the policy's observation transform (as E7.check_start checks it)."""
    import torch
    image = torch.as_tensor(rgb.copy(), device=model.device).permute(2, 0, 1).unsqueeze(0)
    return image.to(model.torch_dtype) * (2.0 / 255.0) - 1.0


TINT = (1.0, 0.6, 0.6)
EDITS = {"T": "rm_target", "O": "rm_other", "a": "arm", "c": "ctrl"}


def edit_frames(protocol, start, references):
    """Each label's scripted run replayed under EditCapture.

    -> ({label: {camera: {variant: [33, H, W, 3] uint8}}}, sizes) with variants native, rm_<label> for both pair labels,
    arm and ctrl, and per-camera edit sizes / checks for the render gates.
    """
    import e7_scripted_future as E7
    from e1_simulator_pairs import run_reference
    from wam_interp.experiments.simulator_edits import EditCapture, dilate, mirror, patch, reach, restore, tint

    pair = protocol["pairs"][str(start["base_task"])]
    config = {**protocol["pilot"], **protocol["reference"], "task_id": start["task_id"], "targets": pair}
    out, sizes = {}, {}
    for label, ref in references.items():
        held = []
        factory = lambda env: held.append(EditCapture(env, list(pair.values()))) or held[0]
        with E7.fixed_task(start["task"], start["states"]):
            arrays, _ = run_reference(config, start["index"], label, commands=ref.arrays["commands"], capture=False,
                                      capture_factory=factory)
        out[label], sizes[label] = {}, {}
        for cam in ("agentview", "wrist"):
            recs = held[0].records[cam][-33:]  # control steps 0-32; earlier renders are reset / warmup
            native = np.stack([r["rgb"] for r in recs])
            if not (np.array_equal(native, arrays[cam]) and np.array_equal(arrays[cam], ref.arrays[cam])):
                raise RuntimeError(f"Edit replay of {label} differs from the scripted run ({cam})")
            robot = np.stack([r["robot"] for r in recs])
            objs = {lab: np.stack([r["masks"][name] for r in recs]) for lab, name in pair.items()}
            scene = ~robot & ~np.logical_or.reduce(list(objs.values()))
            center = mirror(robot[0])  # fixed over the run: a moving patch would itself be a motion cue
            ctrl = np.stack([patch(s, a, center) for s, a in zip(scene, robot)])
            raw = {lab: np.stack([r["removed"][name] for r in recs]) for lab, name in pair.items()}
            removed, restored = {}, {}
            for lab, v in raw.items():
                removed[lab], restored[lab] = restore(native, v, robot, objs[lab])
            out[label][cam] = {"native": native, **{f"rm_{lab}": v for lab, v in removed.items()},
                               "arm": np.stack([tint(x, m, TINT) for x, m in zip(native, robot)]),
                               "ctrl": np.stack([tint(x, m, TINT) for x, m in zip(native, ctrl)])}
            changed = {lab: (v != native).any(-1) for lab, v in raw.items()}  # the raw render, before restore
            sizes[label][cam] = {
                "robot_restored_px": {lab: int(m.sum()) for lab, m in restored.items()},
                "robot_restored_max_abs": {lab: int(np.abs(raw[lab].astype(int) - native)[m].max(initial=0))
                                           for lab, m in restored.items()},
                "robot_changed_after_restore_1px": {lab: int(((v != native).any(-1) & robot & ~dilate(objs[lab]).any(0))
                                                             .sum()) for lab, v in removed.items()},
                "object_px": {lab: m.sum((1, 2)).tolist() for lab, m in objs.items()},
                "removed_changed_px": {lab: c.sum((1, 2)).tolist() for lab, c in changed.items()},
                "robot_changed_outside_object": {lab: int((changed[lab] & robot & ~objs[lab].any(0)).sum())
                                                 for lab in pair},
                # multisampled RGB blends the object into robot pixels on its edge
                "robot_changed_outside_object_1px": {lab: int((changed[lab] & robot & ~dilate(objs[lab]).any(0)).sum())
                                                     for lab in pair},
                "robot_changed_max_dist_px": {lab: reach(changed[lab] & robot, objs[lab].any(0)) for lab in pair},
                "arm_px": robot.sum((1, 2)).tolist(), "ctrl_px": ctrl.sum((1, 2)).tolist(),
                "ctrl_overlap": int((ctrl & ~scene).sum())}
    return out, sizes


def edited_clips(frames, label, other, steps):
    """{x: (future clip, present frame)} for edits T, O, a, c of the label's run; frame 0 of each clip is its present."""
    from wam_interp.experiments.simulator_video import paired_camera_clip

    variant = {"T": f"rm_{label}", "O": f"rm_{other}", "a": "arm", "c": "ctrl"}
    clip = lambda v: paired_camera_clip(frames["agentview"][v][steps], frames["wrist"][v][steps])
    return {x: clip(v) for x, v in variant.items()}


def clips(references, frame_steps, slow, timed=False):
    """{name: clip} for each pair label: E7's clip, then the timing clips (if timed) or the half-speed clip (if slow)
    and the dimmed clip."""
    from wam_interp.experiments.simulator_video import paired_camera_clip

    half = [s // 2 for s in frame_steps]  # the same scripted run, half as far in the same time
    out = {}
    for label, ref in references.items():
        out[label] = ref.clip
        if timed:
            for suffix, idx in timing(frame_steps).items():
                clip = paired_camera_clip(ref.arrays["agentview"][idx], ref.arrays["wrist"][idx])
                if suffix == "":
                    if not np.array_equal(clip, ref.clip):
                        raise RuntimeError("Rebuilt normal clip differs from E7's clip")
                else:
                    out[label + suffix] = clip
            continue
        if slow:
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
    if args.sem2b:  # before the pilot's environment exists: one simulator at a time
        frames, sizes = edit_frames(protocol, start, references)
        (folder / "edits.json").write_text(json.dumps(sizes))
        steps = protocol["pilot"]["frame_steps"]
        edited = {lab: edited_clips(frames[lab], lab, other, steps) for lab, other in zip(labels, labels[::-1])}
        presents = {f"rm_{lab}": edited[lab]["T"][0] for lab in labels}
        presents |= {x: edited[labels[0]][x][0] for x in "ac"}
        for x in "ac":
            if not np.array_equal(edited[labels[1]][x][0], presents[x]):
                raise RuntimeError(f"Edited present {x} differs between the two scripted runs")
        for lab, other in zip(labels, labels[::-1]):
            if not np.array_equal(edited[lab]["O"][0], presents[f"rm_{other}"]):
                raise RuntimeError("Removed-object present differs between the two scripted runs")
    config = {**protocol["pilot"], "checkpoint": str(args.checkpoint), "statistics": str(args.dataset_stats),
              "task_id": start["task_id"], "initial_state_index": start["index"],
              "action_seed": protocol["action_seeds"][0]}
    validate_config(config)
    pilot = LiberoPilot(config, adapter, task=start["task"], initial_state=start["states"][start["index"]],
                        create_env=create_libero_environment, reset_env=reset_to_initial_state, step_env=step_libero)
    try:
        observed = E7.check_start(pilot, references, adapter.model)
        _, axis = E7.object_axis(references[labels[0]], labels)
        videos = clips(references, protocol["pilot"]["frame_steps"], not (args.sem2a or args.sem2b or args.timing),
                           timed=args.timing)  # no slow cells in SEM2a/b/TM2
        if args.timing:
            steps = list(range(protocol["pilot"]["frame_steps"][-1] + 1))
            row["scripted_axis_m"] = {lab: ((ref.arrays["eef_position"][steps, :2] - ref.arrays["eef_position"][0, :2])
                                            @ axis).tolist() for lab, ref in references.items()}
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
            futures = {}
            for name, clip in videos.items():
                encoded, _ = encode_reference_video(adapter.model, clip, observed, anchor)
                runs[name] = E7.branch(pilot, encoded["future"], anchor)
                futures[name] = encoded["future"]
            if args.sem2a:
                dark = half(observed)
                obs = replace(native_request.observation, image=model_image(adapter.model, dark))
                pilot.request = pilot.session.request = replace(native_request, seed=seed, observation=obs)
                _, captured, _ = pilot.infer()
                anchor_dark = _array(captured["used"])
                runs["native_odim"] = E7.branch(pilot, None, anchor_dark)
                if not np.array_equal(runs["native_odim"][0].future, anchor_dark):
                    raise RuntimeError("Native branch differs from the native inference (dim observation)")
                for label in labels:
                    for name, clip in ((f"{label}_odim", videos[label]), (f"{label}_odim_dim", videos[f"{label}_dim"])):
                        encoded, _ = encode_reference_video(adapter.model, clip, dark, anchor_dark)
                        runs[name] = E7.branch(pilot, encoded["future"], anchor_dark)
                        futures[name] = encoded["future"]
            if args.sem2b:
                def present_request(key):  # the policy request under the named present (None: the native one)
                    obs = native_request.observation if key is None else replace(
                        native_request.observation, image=model_image(adapter.model, presents[key]))
                    pilot.request = pilot.session.request = replace(native_request, seed=seed, observation=obs)

                anchors = {}
                for key in presents:
                    present_request(key)
                    _, captured, _ = pilot.infer()
                    anchors[key] = _array(captured["used"])
                    runs[f"native_{key}"] = E7.branch(pilot, None, anchors[key])
                    if not np.array_equal(runs[f"native_{key}"][0].future, anchors[key]):
                        raise RuntimeError(f"Native branch differs from the native inference ({key})")
                for lab, other in zip(labels, labels[::-1]):
                    for x, clip in edited[lab].items():
                        key = {"T": f"rm_{lab}", "O": f"rm_{other}"}.get(x, x)
                        for cell, (future, pkey) in {"O0F1": (clip, None), "O1F0": (videos[lab], key),
                                                     "O1F1": (clip, key)}.items():
                            name = f"{lab}_{cell}{x}"
                            present_request(pkey)
                            present, anchor_x = (observed, anchor) if pkey is None else (presents[pkey], anchors[pkey])
                            encoded, _ = encode_reference_video(adapter.model, future, present, anchor_x)
                            runs[name] = E7.branch(pilot, encoded["future"], anchor_x)
                            futures[name] = encoded["future"]
            row["seeds"][str(seed)] = {
                "axis_shift_m": {n: float(np.dot(eef[-1, :2] - eef[0, :2], axis)) for n, (_, eef) in runs.items()},
                "endpoint_m": {n: eef[-1].tolist() for n, (_, eef) in runs.items()},
                "termination": {n: r.metadata["rollout"]["termination"] for n, (r, _) in runs.items()}}
            if args.timing:
                horizon = protocol["pilot"]["frame_steps"][-1]
                if any(len(eef) != horizon + 1 for _, eef in runs.values()):
                    raise RuntimeError(f"A rollout ended before {horizon} steps")
                row["seeds"][str(seed)]["axis_m"] = {n: ((eef[:, :2] - eef[0, :2]) @ axis).tolist()
                                                     for n, (_, eef) in runs.items()}
            np.savez_compressed(folder / f"seed_{seed}.npz", **{f"{n}_eef": eef for n, (_, eef) in runs.items()},
                                **{f"{n}_actions": r.actions for n, (r, _) in runs.items()},
                                **({f"{n}_future": f for n, f in futures.items()} if args.sem2a or args.sem2b else {}))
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
    parser.add_argument("--sem2a", action="store_true", help="also run the dimmed-observation cells (SEM2a)")
    parser.add_argument("--sem2b", action="store_true", help="also run the render-edit cells (SEM2b)")
    parser.add_argument("--timing", action="store_true", help="the timing clips instead of slow/dim (TM2)")
    parser.add_argument("--tasks", type=int, nargs="+", help="only these base tasks (split a run across jobs)")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())

    adapter = load_adapter(args, protocol)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"experiment": "TM2 timing-shifted scripted futures" if args.timing else
              "SEM2b target presence and arm appearance" if args.sem2b else
              "SEM2a present x future lighting" if args.sem2a else "SEM1 slowed and dimmed scripted futures",
              "protocol": protocol,
              "checkpoint": str(args.checkpoint), "source": "source_sha256.txt",  # the job's copy has no .git
              "package_versions": package_versions(), "started": datetime.now(timezone.utc).isoformat(),
              "completed": False, "rows": []}
    path = args.output_dir / "rows.json"
    began = perf_counter()
    for start in E7.id_starts(protocol["id_states"]):
        if args.tasks and start["base_task"] not in args.tasks:
            continue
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
