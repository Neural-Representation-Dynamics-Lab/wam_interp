"""Rebuild training labels from saved E6 executions under the original simulator."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cohorts import digest, load, require
from targets import geometry_sources, signed_values


def steps_for(z):
    """Use the three same-chunk exposures plus the final nine photographs."""
    times = z["imag_t"]
    offsets = times - times[:, :1]
    selected = np.flatnonzero(np.isin(offsets[0], [0, 4, 8]))
    require(len(selected) == 3 and (offsets[:, selected] == [0, 4, 8]).all(), "Offset mismatch")
    stop = len(z["pred"]) - 1
    require(times[:, selected].max() <= stop, "Unexecuted time")
    return np.unique(np.r_[times[:, selected].ravel(), np.arange(stop - 8, stop + 1)])


def extract_one(folder, case, env, goals, groups, boxes, out):
    from measurement_clock import restore_measurements
    from supervisor_inputs import checks

    file = folder / case["archive"]
    require(digest(folder / "check.json") == case["check"], "Archive metadata changed")
    require(digest(file) == load(folder / "check.json")["sha256"][case["archive"]], "Archive changed")
    meta = load(file.with_suffix(".json"))
    require(
        [s.strip("()").split() for s in meta["predicates"]] == [list(g) for g in goals],
        "Goal order differs",
    )
    with np.load(file, allow_pickle=False) as z:
        t = steps_for(z)
        sim, obj, expected = (z[k][t] for k in ("sim_state", "obj_pos", "pred"))
        require(
            bool(expected[-1].all()) == meta["success"] and not expected[:-1].all(1).any(),
            "Mismatch between stopping time and success",
        )
    require(len(t) and len(sim) == len(expected), "Incomplete states")
    labels = np.full((len(t), 2), -1, np.int8)
    for j, g in enumerate(groups):
        labels[:, j] = expected[:, g].all(1)
    geom, rectangles, residual = [], [], []
    for step, state, recorded, truth in zip(t, sim, obj, expected, strict=True):
        xyz, values = restore_measurements(env, state, meta["objects"], cached=True)
        error = np.abs(xyz - recorded).max()
        require(error < 1e-6, f"Object alignment error {error} at {step}")
        residual.append(error)
        bits = [bool(env.env._eval_predicate(g)) for g in goals]
        rule = [
            all(checks([r for r in values if r[0].startswith(f"item {j + 1} ")])) for j in range(len(goals))
        ]
        require(bits == rule == truth.tolist(), f"Clock mismatch at {step}: {bits} {rule} {truth}")
        geom.append(signed_values(values, groups))
        rectangles.append(boxes(meta["camera"]))
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            t=t,
            labels=labels,
            margins=np.stack(geom),
            boxes=np.stack(rectangles),
            max_error=max(residual),
            components=expected.size,
            check=case["check"],
            source=digest(Path(__file__)),
            teacher=digest(Path(__file__).with_name("targets.py")),
        )
    os.replace(tmp, out)


def run(args):
    from libero.libero.envs.env_wrapper import ControlEnv
    import corr2_capture as cc
    from corr2 import vlm
    from wam_interp.evaluations.LIBERO.environment import get_benchmark_module, _bddl_path

    roots = load(args.manifest / "roots.json")
    rows = load(args.manifest / "index.json")
    require(
        digest(args.manifest / "index.json") == load(args.manifest / "support.json")["index"],
        "Index changed",
    )
    suite = (
        cc._get_suite("libero_10")
        if args.suite == "idb"
        else cc.identify_benchmark(cc.LiberoPlusEvalConfig(task_suite_name="libero_10", task_ids=None))[0]
    )
    groups = {}
    for i, row in enumerate(rows):
        if row["suite"] == args.suite and row["task"] % args.shards == args.shard:
            # The XML placement of fixed fixtures depends on the reset seed.
            # A saved physics vector alone does not restore those transforms.
            groups.setdefault((row["task"], row["task_index"], row["seed"]), []).append((i, row))
    args.out.mkdir(exist_ok=True, parents=True)
    tested = set()
    for (task, tid, seed), cases in sorted(groups.items()):
        if args.smoke:
            if task in tested:
                continue
            tested.add(task)
            cases = cases[:1]
        ref = suite.get_task(tid)
        require(ref.name.startswith(vlm.TASKS[task]), "Task identity mismatch")
        source = _bddl_path(ref, get_benchmark_module()[1])
        env = ControlEnv(
            bddl_file_name=str(source),
            use_camera_obs=False,
            has_renderer=False,
            has_offscreen_renderer=False,
        )
        try:
            env.seed(seed)
            env.reset()
            goals = env.env.parsed_problem["goal_state"]
            desc = ["(" + " ".join(g) + ")" for g in goals]
            unit = vlm.units(SimpleNamespace(task=task, meta={"predicates": desc}))
            cols = [g for _, g in unit]
            boxes = geometry_sources(env.env, goals, cols)
            for i, row in cases:
                file = args.out / f"{i:05d}.npz"
                if file.exists():
                    with np.load(file) as z:
                        require(
                            str(z["check"]) == row["check"]
                            and str(z["source"]) == digest(Path(__file__))
                            and str(z["teacher"]) == digest(Path(__file__).with_name("targets.py")),
                            "Existing archive belongs to another version",
                        )
                    continue
                folder = Path(roots[row["panel"]]) / "runs" / row["case"]
                try:
                    extract_one(folder, row, env, goals, cols, boxes, file)
                except Exception:
                    print("Error", i, row["case"], flush=True)
                    raise
            print("Checked", task, tid, len(cases), flush=True)
        finally:
            env.close()
        gc.collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=("idb", "ood"))
    cli.add_argument("manifest", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--smoke", action="store_true", help="Check one episode per assigned base task")
    options = cli.parse_args()
    require(0 <= options.shard < options.shards, "Invalid shard")
    sys.path.insert(
        0,
        str(
            Path(
                os.environ.get(
                    "READER_TOOLS",
                    Path(__file__).resolve().parents[2] / "experiment_results/e6_goal_readers",
                )
            )
        ),
    )
    run(options)
