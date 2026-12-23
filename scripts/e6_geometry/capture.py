"""Optional re-collection of reader inputs using the pinned five-policy CORR2 capture API.

The original runs also kept action traces and other assets for E6. Those are not
inputs to this study. This command records only what the reader pipeline needs.
Run separately inside each benchmark's simulator environment.
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np

from cohorts import PANELS, POLICIES, SUITES, digest, load, require, save

ORDER = {**PANELS, "prospective": (3, (5,))}
SETTINGS = Path(__file__).with_name("variants.json")
CAPTURE_SHA256 = "6c1263496cb91da878ad318cd8f0dca4c9a283d2af78a71a571820dbf5f83a0f"


def state_order(task):
    def priority(n):
        return sha256(f"e6-15dec-v1:{task}|{n}".encode()).hexdigest()

    return sorted(range(35, 50), key=priority)


def plan(panel, suite):
    settings = load(SETTINGS)
    offset = 0
    for key, (count, _) in ORDER.items():
        if key == panel:
            break
        offset += count
    require(panel in ORDER and suite in SUITES, "Unknown panel or benchmark")
    rows = []
    for task in range(10):
        ids = settings[panel][task]
        require(len(ids) == count, "Unexpected LIBERO-Plus assignment")
        for slot, tid in enumerate(ids):
            rows.append(
                dict(
                    base=task,
                    slot=slot,
                    task_index=task if suite == "idb" else tid,
                    init=state_order(task)[offset + slot],
                )
            )
    return rows


def seed_for(rep, task, slot):
    return 100000 * (rep + 1) + 6000 * task + (2000 if rep <= 2 else 1000) * slot


def fingerprint(state):
    return sha256(np.ascontiguousarray(state, dtype="<f8").tobytes()).hexdigest()


def select(cc, root, panel, group, model):
    from corr2 import vlm
    from wam_interp.evaluations.LIBERO.environment import (
        bddl_source_name,
        get_benchmark_module,
    )

    rows = plan(panel, group)
    cls = cc.LiberoEvalConfig if group == "idb" else cc.LiberoPlusEvalConfig
    ids = tuple(sorted({r["task_index"] for r in rows}))
    cfg = cls(task_suite_name="libero_10", task_ids=ids, **cc.PROTOCOL[model])
    cfg.validate()
    pool = {tid: (name, task, states, cat) for name, tid, task, states, cat in cc.tasks(cfg)}
    require(set(pool) == set(ids), "Incomplete benchmark")
    for row in rows:
        _, task, states, cat = pool[row["task_index"]]
        require(task.name.startswith(vlm.TASKS[row["base"]]), "Wrong task variant")
        path = (
            Path(get_benchmark_module()[1]("bddl_files"))
            / task.problem_folder
            / bddl_source_name(task.bddl_file)
        )
        match = re.search(r"\(:language\s+([^)]*)\)", path.read_text())
        require(match is not None, "Missing language")
        row.update(
            initial_hash=fingerprint(states[row["init"]]),
            category=cat,
            instruction=match.group(1).strip(),
            file=task.bddl_file,
            language=task.language,
            fresh_target=panel == "repeat",
        )
    save(root / (group + ".json"), rows)
    if (root / "idb.json").exists() and (root / "ood.json").exists():
        a, b = load(root / "idb.json"), load(root / "ood.json")
        for left, right in zip(a, b, strict=True):
            require(
                all(left[k] == right[k] for k in ("base", "slot", "init", "initial_hash", "instruction")),
                "The variant changed the starting state or instruction",
            )
        save(
            root / "cohort-lock.json",
            dict(
                panel=panel,
                capture=CAPTURE_SHA256,
                variants=digest(SETTINGS),
                selector=digest(Path(__file__)),
                idb=digest(root / "idb.json"),
                ood=digest(root / "ood.json"),
            ),
        )
    return cfg, rows, pool


def write(cc, path, meta, cap, result, elapsed, env):
    stem = path / "episodes" / "episode"
    meta.update(success=bool(result.success), n_steps=len(cap.rows))
    cap.write(stem, meta)
    arrays = cap.arrays()
    files = [stem.with_suffix(ext) for ext in (".npz", ".json")]
    report = cc.checks(cap, arrays, env, elapsed, files)
    require(
        report["branches"] == 0
        and len(arrays["t0"]) > 1
        and bool(arrays["pred"][-1].all()) == meta["success"]
        and np.isfinite(arrays["action"][:-1]).all(),
        "Incomplete episode",
    )
    expected = meta["effective_seed"] + int(meta["model"] == "lingbot_va") + np.arange(len(arrays["t0"]))
    for name in ("vseed", "aseed"):
        require(np.array_equal(arrays[name], expected), "Incorrect noise seeds")
    steps = np.unique(np.r_[[c["t0"] for c in cap.chunks], np.arange(len(cap.rows) - 9, len(cap.rows))])
    require(steps[0] >= 0, "Missing ending images")
    observed = path / "observed.npz"
    np.savez(observed, t=steps, front=np.array([cc.jpg(cap.rows[i]["frame"]) for i in steps], dtype=object))
    save(
        path / "check.json",
        dict(meta=meta, sha256={f.relative_to(path).as_posix(): digest(f) for f in files + [observed]}),
    )
    (path / "DONE").touch()


def run(args):
    import corr2_capture as cc

    require(
        digest(Path(cc.__file__)) == CAPTURE_SHA256, "Expected the pinned five-policy CORR2 capture source"
    )
    root = args.root / args.panel
    root.mkdir(parents=True, exist_ok=True)
    cfg, rows, pool = select(cc, root, args.panel, args.suite, args.model)
    if args.select:
        return
    require((root / "cohort-lock.json").exists(), "Select both benchmark variants before collecting")
    require(args.checkpoint and args.checkpoint.exists(), "Missing local policy checkpoint")
    net = None
    reps = ORDER[args.panel][1]
    if args.first_only:
        rows, reps = rows[:1], reps[:1]
    for rep in reps:
        for row in rows:
            if (root / "STOP").exists():
                raise SystemExit("Stopped before next episode")
            t, s, tid, init = (row[k] for k in ("base", "slot", "task_index", "init"))
            dest = root / "runs" / args.model / args.suite / str(rep) / f"t{t:02d}s{s}"
            actual = seed_for(rep, t, s)
            if (dest / "DONE").exists():
                recorded = load(dest / "check.json")["meta"]
                require(
                    recorded["effective_seed"] == actual
                    and recorded["initial_hash"] == row["initial_hash"],
                    "Existing episode conflicts with assignment",
                )
                continue
            require(not dest.exists(), "Existing incomplete episode")
            if net is None:
                net = cc.load(args.model, args.checkpoint, 0)
            suite, task, states, cat = pool[tid]
            task = task._replace(language=row["instruction"])
            adjusted = actual - cc._episode_seed(0, tid, init)
            meta = dict(
                model=args.model,
                suite=suite,
                task_id=tid,
                bddl_file=task.bddl_file,
                instruction=task.language,
                loader_instruction=row["language"],
                init_id=init,
                initial_hash=row["initial_hash"],
                seed=(rep + 1) * 100000,
                effective_seed=actual,
                native_base=adjusted,
                rep=rep,
                base=t,
                slot=s,
                replan_steps=cfg.replan_steps,
                action_horizon=cfg.action_horizon,
                category=cat,
                study_panel=args.panel,
            )
            cap, result, elapsed, envs = cc.episode(
                *net, task, tid, init, states[init], adjusted, (0, [], []), cfg
            )
            try:
                dest.parent.mkdir(exist_ok=True, parents=True)
                with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
                    tmp = Path(staging) / "capture"
                    write(cc, tmp, meta, cap, result, elapsed, envs[0])
                    os.rename(tmp, dest)
            finally:
                for env in envs:
                    env.close()
                del cap, envs
                gc.collect()
            print(args.model, args.suite, rep, t, s, "recorded", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--panel", choices=tuple(ORDER), required=True)
    cli.add_argument("--suite", choices=SUITES, required=True)
    cli.add_argument("--model", choices=POLICIES, default="fastwam_idm")
    cli.add_argument("--select", action="store_true")
    cli.add_argument("--first-only", action="store_true", help="Capture only the first preselected example")
    cli.add_argument("--checkpoint", type=Path, help="Policy folder consumed by corr2_capture.load")
    run(cli.parse_args())
