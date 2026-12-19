"""Check seed consistency and sensitivity to any alignment or projection flag at a start."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import repeat_trajectories as rt
from analyze_followup import compare_tasks, interval_errors, interval_summary
from posthoc import TAU
from terminal import write_json


def check_episode(folder, stem):
    data = json.loads((folder / "check" / f"{stem}.json").read_text())
    align = data["align"]["summary"]
    rows = data["projection"]["steps"]
    visible = [p for p in rows if p["mask_px"] >= 300]
    misses = [p for p in visible if not p["in_box"]]
    return dict(alignment=align["gate_rt_pass"], high_motion=align["high_motion_chunks"],
                rt_zero_fraction=align["rt_offset0_frac"], projection_checks=len(visible),
                misses=len(misses), max_missed_distance=max([p["dist_px"] for p in misses], default=None))


def inventory(root, repeats, group, seeds):
    starts = defaultdict(dict)
    flags = {}
    diagnostics = {}
    for seed in seeds:
        if seed == 42:
            jobs = list(root.glob("ood-*" if group == "ood" else "idb-?"))
        else:
            jobs = [repeats / f"repeat-{group}-{seed}"]
        counters = Counter()
        for job in jobs:
            for f in (job / "episodes").glob("*.json"):
                meta = json.loads(f.read_text())
                key = f.stem.removesuffix(f"_s{seed}")
                if f.stem == key or seed in starts[key] or meta["seed"] != seed:
                    raise ValueError(f"Inconsistent seed or duplicate for {f}")
                starts[key][seed] = bool(meta["success"])
                check = check_episode(job, f.stem)
                if not check["alignment"] or check["misses"]:
                    flags[f.stem] = check
                counters["projection_checks"] += check["projection_checks"]
                counters["projection_misses"] += check["misses"]
                counters["episodes"] += 1
                counters["successes"] += int(meta["success"])
        diagnostics[str(seed)] = dict(counters)
    if len(starts) != (49 if group == "ood" else 20) or any(set(seeds) != d.keys() for d in starts.values()):
        raise ValueError(f"Incomplete seed coverage for {group}")
    affected = {stem.rsplit("_s", 1)[0] for stem in flags}
    patterns = Counter("".join(str(int(row[s])) for s in seeds) for row in starts.values())
    return {"by_seed": diagnostics, "outcomes": dict(sorted(patterns.items())), "flags": flags,
            "affected_starts": sorted(affected), "mixed_outcome_starts": sum(len(set(d.values())) > 1 for d in starts.values())}


def audit(root, repeats):
    seeds = (42, *rt.SEEDS)
    results = {"seeds": list(seeds)}
    clean = {}
    for group in ("ood", "idb"):
        results[group] = inventory(root, repeats, group, seeds)
        clean["id" if group == "idb" else group] = ([], {})
    for group, seed, eps, ms, _ in rt.batches(root, repeats):
        affected = set(results[group]["affected_starts"])
        valid = [e for e in eps if e.stem.rsplit("_s", 1)[0] not in affected]
        counts = Counter(e.task for e in valid)
        kept = [e for e in valid if counts[e.task] >= 2]
        if not kept:
            raise ValueError("No other-start lookups remain")
        cases, rows = clean["id" if group == "idb" else group]
        cases.extend(kept)
        rows.update(interval_errors(kept, ms))
        results[group]["remaining_starts_per_task"] = {str(t): n for t, n in counts.items() if n >= 2}
    results["strict"] = {}
    for key, cutoff in (("filtered", TAU), ("all", np.inf)):
        result = {name: interval_summary(eps, rows, cutoff) for name, (eps, rows) in clean.items()}
        result["matched"] = compare_tasks({name: rt.collapse(eps, rows, cutoff)
                                           for name, (eps, rows) in clean.items()}, np.inf)
        results["strict"][key] = result
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "repeats", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.root, args.repeats))
