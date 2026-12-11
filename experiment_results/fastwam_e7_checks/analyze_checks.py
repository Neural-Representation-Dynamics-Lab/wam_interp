"""Analyse the arm A checks fixed in PROTOCOL.md.

Source episodes (each variant on its source seed, under source/ood/<arm>): successes out of 49 per
condition, rollout against roundtrip (exact McNemar), and the dose-response over time offsets. Arm A rerun
(eval/ood/rollout): whether it repeats the first run, and per call the Spearman correlation between match
distance and the executed-chunk difference, with a 95% interval from resampling variants, and the median
difference by distance bin. Writes summary.json. Needs numpy and scipy.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "fasterwam_e7_pilot"
sys.path.insert(0, str(PILOT))
from analyze import mcnemar, wilson  # noqa: E402

FIRST_RUN = HERE.parent / "fastwam_e7_rescue" / "rollout"
EVAL = HERE / "eval" / "ood" / "rollout"
OFFSETS = {-8: "rollout-8", -4: "rollout-4", 0: "rollout", 4: "rollout+4", 8: "rollout+8"}
BINS_M = (0.0, 0.01, 0.024, 0.05, np.inf)
SEEDS = (47, 48, 49, 50, 51)
BOOT = 10_000


def trials(folder):
    out = {}
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        if not report.get("completed"):
            raise SystemExit(f"{path} did not complete")
        if report["model"]["source_state"]["dirty"]:
            raise SystemExit(f"{path} ran from a dirty checkout")
        for t in report["trials"]:
            key = (report["config"]["seed"], t["task_id"])
            if key in out:
                raise SystemExit(f"{key} appears twice in {folder}")
            out[key] = {**t, "revision": report["model"]["source_state"]["revision"],
                        "offset": report["config"]["run_metadata"].get("offset_steps", 0)}
    return out


def calls(arm):
    rows = [(k[1], c["rescue"]["distance_m"], c["rescue"]["action_abs_diff"]["executed"])
            for k, t in sorted(arm.items()) for c in t["inference_metadata"]]
    variants, distance, moved = (np.array(x) for x in zip(*rows))
    return variants, distance, moved


def call_level(arm):
    variants, distance, moved = calls(arm)
    rho = spearmanr(distance, moved).statistic
    groups = [np.flatnonzero(variants == v) for v in np.unique(variants)]
    rng = np.random.default_rng(0)
    draws = sorted(spearmanr(distance[index], moved[index]).statistic
                   for index in (np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
                                 for _ in range(BOOT)))
    bins = {}
    for low, high in zip(BINS_M[:-1], BINS_M[1:]):
        inside = (distance >= low) & (distance < high)
        bins[f"{low * 100:g} to {high * 100:g} cm"] = {
            "calls": int(inside.sum()), "median_executed_diff": float(np.median(moved[inside])) if inside.any() else None}
    return {"calls": len(distance), "spearman": float(rho),
            "spearman_bootstrap95": [float(draws[int(0.025 * BOOT)]), float(draws[int(0.975 * BOOT)])],
            "median_executed_diff": float(np.median(moved)), "by_distance": bins}


def successes(arm):
    k, n = sum(t["success"] for t in arm.values()), len(arm)
    return {"successes": k, "n": n, "wilson95": wilson(k, n)}


def matches(trial):
    return [(c["rescue"]["distance_m"], c["rescue"]["future_abs_diff"]) for c in trial["inference_metadata"]]


def differing_episodes(rerun, first):
    """Keys whose outcome, actions, simulator states or per-call match differ between the rerun and the first run."""
    differ = []
    for key in sorted(rerun):
        name = f"seed{key[0]}_{key[1]}_0.npz"
        a, b = np.load(FIRST_RUN / "rollouts" / name), np.load(EVAL / "rollouts" / name)
        if (rerun[key]["success"] != first[key]["success"] or matches(rerun[key]) != matches(first[key])
                or any(a[f].shape != b[f].shape or not np.array_equal(a[f], b[f]) for f in ("actions", "states"))):
            differ.append(list(key))
    return differ


def main():
    sources = json.loads((HERE / "sources.json").read_text())
    expected = {(int(re.match(r"seed(\d+)_", Path(p).name).group(1)), int(v)) for v, p in sources.items()}
    arms = {name: trials(HERE / "source" / "ood" / name) for name in [*OFFSETS.values(), "roundtrip"]}
    for name, arm in arms.items():
        if set(arm) != expected:
            raise SystemExit(f"{name} covers {len(set(arm) & expected)} of {len(expected)} source episodes")
    first_calls = {name: max(t["inference_metadata"][0]["rescue"]["distance_m"] for t in arm.values())
                   for name, arm in arms.items()}

    rollout, roundtrip = arms["rollout"], arms["roundtrip"]
    only_roundtrip = sum(roundtrip[k]["success"] and not rollout[k]["success"] for k in expected)
    only_rollout = sum(rollout[k]["success"] and not roundtrip[k]["success"] for k in expected)
    by_factor = defaultdict(lambda: defaultdict(int))
    for name, arm in arms.items():
        for t in arm.values():
            by_factor[t["category"]][name] += t["success"]
    summary = {
        "revisions": sorted({t["revision"] for arm in arms.values() for t in arm.values()}),
        "source": {name: successes(arm) for name, arm in arms.items()},
        "source_first_call_max_distance_m": first_calls,
        "roundtrip_max_anchor_error": max(c["rescue"]["anchor_error"] for t in roundtrip.values()
                                          for c in t["inference_metadata"]),
        "rollout_vs_roundtrip": {"only_rollout": only_rollout, "only_roundtrip": only_roundtrip,
                                 "mcnemar_p": mcnemar(only_rollout, only_roundtrip)},
        "source_by_factor": {c: dict(v) for c, v in sorted(by_factor.items())},
        "dose_response": {str(o): {"successes": sum(t["success"] for t in arms[n].values()),
                                   "median_executed_diff": float(np.median(calls(arms[n])[2]))}
                          for o, n in OFFSETS.items()},
        "source_call_level": {name: call_level(arm) for name, arm in arms.items()},
    }

    if EVAL.exists():
        rerun = trials(EVAL)
        first = trials(FIRST_RUN)
        variants = {int(v) for v in sources}
        want = {(s, v) for s in SEEDS for v in variants}
        if set(rerun) != want:
            raise SystemExit(f"the rerun covers {len(set(rerun) & want)} of {len(want)} episodes")
        summary["rerun"] = {"successes": successes(rerun), "first_run": successes({k: first[k] for k in want}),
                            "differ_from_first_run": differing_episodes(rerun, first), "call_level": call_level(rerun)}

    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("source", "rollout_vs_roundtrip", "dose_response", "rerun") if k in summary},
                     indent=1))


if __name__ == "__main__":
    main()
