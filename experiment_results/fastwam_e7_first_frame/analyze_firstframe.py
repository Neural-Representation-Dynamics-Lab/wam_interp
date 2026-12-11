"""Analyse the first_frame runs as fixed in PROTOCOL.md.

OOD: per variant, successes over seeds 42 to 46 under first_frame minus those under idm (the normal runs), compared
over the 140 variants by exact sign-flip; pooled successes and exact McNemar over the 700 (seed, variant) pairs. ID:
successes and exact McNemar over the 50 episodes. Descriptive: per seed, per factor, steps where both succeed, and
the variants that fail in all five seeds under one condition only. Writes summary.json.
"""

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
sys.path.insert(0, str(HERE.parent / "fastwam_e7_validity"))
from analyze_validity import NORMAL, compare, rate, sign_flip_p, trials  # noqa: E402

REVISION = "a523345"
SEEDS = range(42, 47)


def ours(arm):
    folder = RUNS / arm / "first_frame"
    for path in folder.glob("*.json"):
        report = json.loads(path.read_text())
        state = report["model"]["source_state"]
        if state["dirty"] or not state["revision"].startswith(REVISION):
            raise SystemExit(f"{path} is from a dirty checkout or not from {REVISION}")
        if report["config"]["inference_options"] != {"condition": "first_frame"}:
            raise SystemExit(f"{path} did not run under first_frame")
    return trials(folder, arm, ours=False)


def paired(arm):
    first_frame, idm = ours(arm), trials(NORMAL[arm], arm, ours=False)
    if set(first_frame) != set(idm):
        raise SystemExit(f"{arm}: the first_frame and idm runs cover different episodes")
    return first_frame, idm


def steps(first_frame, idm):
    """Median policy steps under each condition over the episodes both solve."""
    both = [k for k in first_frame if first_frame[k]["success"] and idm[k]["success"]]
    return {"episodes": len(both), "first_frame": statistics.median(first_frame[k]["policy_steps"] for k in both),
            "idm": statistics.median(idm[k]["policy_steps"] for k in both)}


def per_variant(runs):
    counts = Counter()
    for (_, variant), trial in runs.items():
        counts[variant] += trial["success"]
    return counts


def against(a, b, variants):
    differences = [a[v] - b[v] for v in variants]
    return {"variants": len(variants), "higher": sum(d > 0 for d in differences),
            "lower": sum(d < 0 for d in differences), "equal": differences.count(0),
            "mean_difference": statistics.mean(differences), "sign_flip_p": sign_flip_p(differences)}


def ood():
    first_frame, idm = paired("ood")
    keys = sorted(first_frame)
    variants = sorted({v for _, v in keys})
    if len(keys) != len(variants) * len(SEEDS) or {s for s, _ in keys} != set(SEEDS):
        raise SystemExit("ood: not every variant has seeds 42 to 46")
    counts = {"first_frame": per_variant(first_frame), "idm": per_variant(idm)}
    category = {v: first_frame[(SEEDS[0], v)]["category"] for v in variants}
    factors = defaultdict(list)
    for v in variants:
        factors[category[v]].append(v)
    return {
        "first_frame": rate(first_frame), "idm": rate(idm), "pairs": compare(idm, first_frame, keys),
        "by_variant": against(counts["first_frame"], counts["idm"], variants),
        "by_seed": {s: {name: sum(runs[(s, v)]["success"] for v in variants)
                        for name, runs in (("first_frame", first_frame), ("idm", idm))} for s in SEEDS},
        "by_factor": {f: {"episodes": len(vs) * len(SEEDS),
                          "first_frame": sum(counts["first_frame"][v] for v in vs),
                          "idm": sum(counts["idm"][v] for v in vs),
                          **{k: x for k, x in against(counts["first_frame"], counts["idm"], vs).items()
                             if k in ("higher", "lower", "equal")}} for f, vs in sorted(factors.items())},
        "never_only_first_frame": [v for v in variants if not counts["first_frame"][v] and counts["idm"][v]],
        "never_only_idm": [v for v in variants if not counts["idm"][v] and counts["first_frame"][v]],
        "never_both": [v for v in variants if not counts["first_frame"][v] and not counts["idm"][v]],
        "always_both": sum(counts["first_frame"][v] == counts["idm"][v] == len(SEEDS) for v in variants),
        "steps_where_both_succeed": steps(first_frame, idm),
    }


def in_distribution():
    first_frame, idm = paired("id")
    keys = sorted(first_frame)
    tasks = sorted({task for task, _ in keys})
    return {"first_frame": rate(first_frame), "idm": rate(idm), "pairs": compare(idm, first_frame, keys),
            "by_task": {task: sum(first_frame[k]["success"] for k in keys if k[0] == task) for task in tasks},
            "first_frame_failures": [list(k) for k in keys if not first_frame[k]["success"]],
            "steps_where_both_succeed": steps(first_frame, idm)}


def main():
    summary = {"id": in_distribution(), "ood": ood()}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
