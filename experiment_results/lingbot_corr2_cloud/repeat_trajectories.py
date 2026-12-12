"""Track and analyze LingBot-VA repeats without requiring goal labels."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import analyze_followup as af
import terminal
from corr2 import run, track
from corr2.load import episode, frames, project
from posthoc import TAU

SEEDS = (1042, 2042)


def tracks(ep, tracker):
    """The point-tracking subset of corr2.run.measure. Preserve all object queries."""
    points = np.concatenate([ep.eef[ep.t0, None], ep.obj[ep.t0]], axis=1)
    seeds = project(points, ep.cam)
    return {f"tr_{src}": np.stack([tracker(frames(images, ep.cam), start)
                                  for images, start in zip(ep.jpg[src], seeds, strict=True)])
            for src in run.SOURCES}


def validate(ep, folder, prior, seed):
    if (ep.stem != prior.stem.removesuffix("_s42") + f"_s{seed}" or ep.meta["seed"] != seed
            or any(ep.meta[k] != prior.meta[k] for k in (
                "model", "suite", "task_id", "init_id", "category", "bddl_file", "instruction", "replan_steps",
                "action_horizon", "imagined", "predicates"))):
        raise ValueError(f"Condition mismatch for {ep.stem}")
    with np.load(folder / "episodes" / f"{ep.stem}.npz") as data:
        intended = seed + ep.meta["task_id"] * 1_000_003 + ep.meta["init_id"] + 1 + np.arange(len(ep.it))
        for k in ("vseed", "aseed"):
            if not np.array_equal(data[k], intended):
                raise ValueError(f"Unexpected {k} in {ep.stem}")
    real, _, partial = terminal.endpoint(ep, folder / "episodes")
    report = json.loads((folder / "check" / f"{ep.stem}.json").read_text())
    ctl = report["terminal_control"]
    missing = int(ep.T - 1 - ep.it[-1, -1])
    if ctl != dict(step=ep.T - 1, post_episode_frames=missing, repeated_final_frames=(-missing) % 4):
        raise ValueError(f"Incorrect terminal control for {ep.stem}")
    rt = (folder / "terminal_rt" / f"{ep.stem}.jpg").read_bytes()
    frames([real, rt], ep.cam)
    if not partial and rt != ep.jpg["rt"][-1, -1]:
        raise ValueError("Unpadded reconstruction differs at a full chunk boundary")
    return {"align": report["align"]["summary"]["gate_rt_pass"],
            "projection_misses": sum(1 for row in report["projection"]["steps"]
                                     if row["mask_px"] >= 300 and not row["in_box"]),
            "pad": ctl["repeated_final_frames"], "partial": bool(partial)}


def batches(root, repeats, measure=False):
    tracker = track.cotracker("cuda") if measure else None
    for group, (prior, ms) in terminal.samples(root):
        yield group, 42, prior, ms, {}
        for seed in SEEDS:
            folder = repeats / f"repeat-{group}-{seed}"
            if (folder / "exit_code").read_text().strip() != "0":
                raise ValueError(f"Capture incomplete in {folder}")
            expected = {e.stem.removesuffix("_s42") + f"_s{seed}": e for e in prior}
            for ext in ("json", "npz"):
                if {p.stem for p in (folder / "episodes").glob(f"*.{ext}")} != expected.keys():
                    raise ValueError(f"Unexpected episode inventory in {folder}")
            out = folder / "tracks"
            if measure:
                out.mkdir(exist_ok=True)
            eps, data, checks = [], {}, {}
            for stem, original in expected.items():
                ep = episode(folder / "episodes" / f"{stem}.npz")
                checks[stem] = validate(ep, folder, original, seed)
                eps.append(ep)
                path = out / f"{stem}.npz"
                if measure and not path.exists():
                    tr = tracks(ep, tracker)
                    with path.with_suffix(".tmp").open("wb") as f:
                        np.savez_compressed(f, **tr)
                    path.with_suffix(".tmp").replace(path)
                    print("tracked", stem, flush=True)
                with np.load(path) as f:
                    data[stem] = dict(f)
                for src in run.SOURCES:
                    a = data[stem]["tr_" + src]
                    if a.shape != (*ep.it.shape, 1 + len(ep.objects), 2) or not np.isfinite(a).all():
                        raise ValueError(f"Invalid tracks for {stem}")
            yield group, seed, eps, data, checks


def collapse(episodes, rows, limit):
    """Average intervals within seed, then eligible seeds within start before task-stratified resampling."""
    kept, means, _ = af.select(episodes, rows, limit)
    clusters = defaultdict(list)
    for e, m in zip(kept, means, strict=True):
        clusters[e.task, e.cluster].append((e, m))
    reps, averages = [], {}
    for values in clusters.values():
        rep = values[0][0]
        reps.append(rep)
        averages[rep.stem] = np.r_[0., np.mean([m for _, m in values], axis=0)][None, :]
    return reps, averages


def analyze(batches):
    by_group = {"ood": ([], {}), "id": ([], {})}
    detail = {}
    for group, seed, eps, ms, checks in batches:
        # The lookup pool always has the same size as in the original run, and no other seed of this start.
        rows = af.interval_errors(eps, ms)
        key = "id" if group == "idb" else group
        by_group[key][0].extend(eps)
        by_group[key][1].update(rows)
        result = {"episodes": len(eps), "successes": sum(e.success for e in eps), "tracking": run.track_gate(eps, ms),
                  "filtered": af.interval_summary(eps, rows, TAU), "all": af.interval_summary(eps, rows, np.inf)}
        if checks:
            result["controls"] = {"alignment_flags": [k for k, v in checks.items() if not v["align"]],
                                  "projection_misses": {k: v["projection_misses"] for k, v in checks.items()
                                                        if v["projection_misses"]},
                                  "partial": sum(v["partial"] for v in checks.values()),
                                  "pad_histogram": [sum(v["pad"] == p for v in checks.values()) for p in range(4)]}
        detail[f"{key}_{seed}"] = result
    combined = {}
    for group, (eps, rows) in by_group.items():
        combined[group] = {"starts": len({e.cluster for e in eps}), "episodes": len(eps),
                           "successes": sum(e.success for e in eps), "filtered": af.interval_summary(eps, rows, TAU),
                           "all": af.interval_summary(eps, rows, np.inf),
                           "excluded": af.interval_summary(eps, rows, TAU, excluded=True)}
    comparison = {k: af.compare_tasks({g: collapse(eps, rows, limit) for g, (eps, rows) in by_group.items()}, np.inf)
                  for k, limit in (("filtered", TAU), ("all", np.inf))}
    return {"by_seed": detail, "combined": combined, "equal_task_partner_start_means": comparison}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("repeats", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--track", action="store_true")
    args = parser.parse_args()
    terminal.write_json(args.output, analyze(batches(args.root, args.repeats, args.track)))
