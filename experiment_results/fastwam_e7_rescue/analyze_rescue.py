"""Pair the rescue arm with normal on the evaluation seeds, as fixed in PROTOCOL.md.

Reads rollout/*.json and normal/*.json, keeps the variants in sources.json, and checks that both arms
cover the same episodes with the same scene and episode seed and that every rollout report used the
files in sources/. Writes summary.json: success under each arm, the rescue rate (normal failures that
rollout solves), the break rate (normal successes that rollout fails), the exact McNemar test, the same by
factor, the per-call match distance and future latent difference, and coverage at the threshold of the
PROTOCOL.md amendment: calls within it, episodes whose calls all are within it, and the paired measures on
those episodes. Standard library only.
"""

import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PILOT = HERE.parent / "fasterwam_e7_pilot"
sys.path.insert(0, str(PILOT))
from analyze import mcnemar, wilson  # noqa: E402

SEEDS = (47, 48, 49, 50, 51)
EPISODE = ("seed", "initial_state_index", "instruction", "category", "difficulty_level", "name")
THRESHOLD_M = 0.024  # median source motion over one 4-step frame interval, source_motion.json


def trials(folder, variants):
    out = {}
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        if not report.get("completed"):
            raise SystemExit(f"{path} did not complete")
        state = report["model"]["source_state"]
        if state["dirty"]:
            raise SystemExit(f"{path} ran from a dirty checkout")
        for t in report["trials"]:
            if t["task_id"] not in variants:
                continue
            key = (report["config"]["seed"], t["task_id"])
            if key in out:
                raise SystemExit(f"{key} appears twice in {folder}")
            out[key] = {**t, "revision": state["revision"]}
    return out


def rate(k, n):
    return {"successes": k, "n": n, "wilson95": wilson(k, n)}


def paired(normal, rollout, keys):
    failures = [k for k in keys if not normal[k]["success"]]
    successes = [k for k in keys if normal[k]["success"]]
    rescued = sum(rollout[k]["success"] for k in failures)
    broken = sum(not rollout[k]["success"] for k in successes)
    return {"normal": rate(len(successes), len(keys)),
            "rollout": rate(sum(rollout[k]["success"] for k in keys), len(keys)),
            "rescue": rate(rescued, len(failures)), "break": rate(broken, len(successes)),
            "mcnemar_p": mcnemar(rescued, broken)}


def spread(values):
    values = sorted(values)
    return {"n": len(values), "median": statistics.median(values),
            "p90": values[int(0.9 * (len(values) - 1))], "max": values[-1]}


def coverage(distances, keys):
    calls = [d for k in keys for d in distances[k]]
    within = sum(d <= THRESHOLD_M for d in calls)
    return {"calls": len(calls), "within": within, "share": within / len(calls)}


def check_sources(sources):
    digest = {v: hashlib.sha256((REPO / path).read_bytes()).hexdigest() for v, path in sources.items()}
    for path in sorted((HERE / "rollout").glob("*.json")):
        used = json.loads(path.read_text())["config"]["run_metadata"]["sources"]
        if any(entry["sha256"] != digest[v] for v, entry in used.items()):
            raise SystemExit(f"{path} used a source other than the one in sources/")


def main():
    sources = json.loads((HERE / "sources.json").read_text())
    check_sources(sources)
    variants = {int(v) for v in sources}
    normal = trials(HERE / "normal", variants)
    rollout = trials(HERE / "rollout", variants)
    expected = {(s, v) for s in SEEDS for v in variants}
    for name, arm in (("normal", normal), ("rollout", rollout)):
        if set(arm) != expected:
            raise SystemExit(f"{name} covers {len(set(arm) & expected)} of {len(expected)} episodes")
    keys = sorted(expected)
    for k in keys:
        if any(normal[k][f] != rollout[k][f] for f in EPISODE):
            raise SystemExit(f"episode {k} differs between the arms")

    factors, by_variant = defaultdict(list), defaultdict(list)
    for k in keys:
        factors[normal[k]["category"]].append(k)
        by_variant[k[1]].append(k)
    calls = [call["rescue"] for k in keys for call in rollout[k]["inference_metadata"]]
    distances = {k: [call["rescue"]["distance_m"] for call in rollout[k]["inference_metadata"]] for k in keys}
    within = [k for k in keys if max(distances[k]) <= THRESHOLD_M]
    summary = {
        "seeds": list(SEEDS), "variants": len(variants), "episodes": len(keys),
        "revisions": {"normal": sorted({normal[k]["revision"] for k in keys}),
                      "rollout": sorted({rollout[k]["revision"] for k in keys})},
        "overall": paired(normal, rollout, keys),
        "by_factor": {c: paired(normal, rollout, ks) for c, ks in sorted(factors.items())},
        "calls": {"distance_m": spread([c["distance_m"] for c in calls]),
                  "future_abs_diff": spread([c["future_abs_diff"] for c in calls]),
                  "max_anchor_error": max(c["anchor_error"] for c in calls)},
        "coverage": {"threshold_m": THRESHOLD_M,
                     "calls": {g: coverage(distances, ks) for g, ks in {"all": keys, **factors}.items()},
                     "calls_by_variant": {str(v): coverage(distances, ks) for v, ks in sorted(by_variant.items())},
                     "episodes_within": rate(len(within), len(keys)),
                     "paired_within": paired(normal, rollout, within)},
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"overall": summary["overall"], "episodes_within": summary["coverage"]["episodes_within"],
                      "call_coverage": summary["coverage"]["calls"]["all"]}, indent=1))


if __name__ == "__main__":
    main()
