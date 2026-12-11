"""Analyse the branching arm as fixed in PROTOCOL.md.

Evaluation episodes (seeds 47 to 51 on the 49 variants of arm A): branching against arm A (../fastwam_e7_checks/eval)
and against normal (../fastwam_e7_rescue/normal), paired over episodes with the exact McNemar test and with the variant as
the unit (bootstrap over variants, exact sign-flip test), and by factor. Source episodes: branching against arm A
and roundtrip (../fastwam_e7_checks/source), exact McNemar, and the check that every first call equals arm A's. Per call,
the executed-chunk difference against match distance next to arm A, and how far the branched future is from the
source path. Checks that the arms cover the same episodes with the same scene and seed and that every branching
report ran the branch future from 41513d1. Writes summary.json. Needs numpy and scipy.
"""

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
CHECKS = RESULTS / "fastwam_e7_checks"
sys.path.insert(0, str(CHECKS))
sys.path.insert(0, str(RESULTS / "fastwam_e7_unperturbed"))
sys.path.insert(0, str(RESULTS / "fastwam_e7_rescue"))
from analyze_armB import compare, load, rate, same_episodes  # noqa: E402
from analyze_checks import call_level  # noqa: E402
from analyze_rescue import spread, variant_level  # noqa: E402

SEEDS = (47, 48, 49, 50, 51)
REVISION = "41513d1"
FIRST_CALL = ("source_index", "source_frames", "future_abs_diff", "action_abs_diff")
NO_CLEAN_SCENE = ("Camera Viewpoints", "Objects Layout", "Robot Initial States")


def check_branch(folder):
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        meta = report["config"]["run_metadata"]
        if ((meta["future"], meta["offset_steps"]) != ("branch", 0)
                or not report["model"]["source_state"]["revision"].startswith(REVISION)):
            raise SystemExit(f"{path} is not a branching run of PROTOCOL.md")


def first_call_mismatches(branch, arm_a):
    """Source episodes whose first branched call is not at distance zero or gives a future or chunk other than
    arm A's."""
    out = []
    for k in sorted(branch):
        b, a = branch[k]["inference_metadata"][0]["rescue"], arm_a[k]["inference_metadata"][0]["rescue"]
        if b["distance_m"] or any(b[f] != a[f] for f in FIRST_CALL):
            out.append(list(k))
    return out


def first_call_apart(branch):
    """Per source episode with any, the largest per-frame distance of the first branched future from the source
    path. PROTOCOL.md asked for zero; the copy check allows differences of order 1e-9."""
    largest = {k: max(t["inference_metadata"][0]["rescue"]["branch_apart_m"]) for k, t in sorted(branch.items())}
    return {f"{seed}_{variant}": value for (seed, variant), value in largest.items() if value}


def apart(arm):
    """Per call, the largest and the last per-frame distance of the branched future from the source path, in cm."""
    calls = [c["rescue"]["branch_apart_m"] for t in arm.values() for c in t["inference_metadata"]]
    return {"largest_cm": spread([100 * max(c) for c in calls]), "last_frame_cm": spread([100 * c[-1] for c in calls])}


def main():
    sources = json.loads((CHECKS / "sources.json").read_text())
    variants = {int(v) for v in sources}
    source_keys = {(int(re.match(r"seed(\d+)_", Path(p).name).group(1)), int(v)) for v, p in sources.items()}
    eval_keys = {(s, v) for s in SEEDS for v in variants}

    for folder in (HERE / "source/ood/branch", HERE / "eval/ood/branch"):
        check_branch(folder)
    b_source = load(HERE / "source/ood/branch", variants, source_keys)
    a_source = load(CHECKS / "source/ood/rollout", variants, source_keys)
    roundtrip = load(CHECKS / "source/ood/roundtrip", variants, source_keys)
    b_eval = load(HERE / "eval/ood/branch", variants, eval_keys)
    a_eval = load(CHECKS / "eval/ood/rollout", variants, eval_keys)
    normal = load(RESULTS / "fastwam_e7_rescue/normal", variants, eval_keys)
    same_episodes(b_source, a_source, roundtrip)
    same_episodes(b_eval, a_eval, normal)
    mismatches = first_call_mismatches(b_source, a_source)
    if mismatches:
        raise SystemExit(f"first calls differ from arm A in {mismatches}")

    keys, source = sorted(eval_keys), sorted(source_keys)
    factors, by_variant = defaultdict(list), defaultdict(list)
    for k in keys:
        factors[normal[k]["category"]].append(k)
        by_variant[k[1]].append(k)
    plan = [k for k in keys if normal[k]["category"] in NO_CLEAN_SCENE]
    summary = {
        "variants": len(variants), "episodes": len(keys), "seeds": list(SEEDS),
        "revisions": {name: sorted({t["revision"] for t in arm.values()})
                      for name, arm in (("branch", b_eval), ("arm_a", a_eval), ("normal", normal))},
        "eval": {"branch_vs_a": compare(a_eval, b_eval, keys), "branch_vs_normal": compare(normal, b_eval, keys),
                 "a_vs_normal": compare(normal, a_eval, keys)},
        "eval_by_variant": {"branch_vs_a": variant_level(a_eval, b_eval, by_variant),
                            "branch_vs_normal": variant_level(normal, b_eval, by_variant)},
        "eval_by_factor": {c: {"branch_vs_a": compare(a_eval, b_eval, ks), "branch_vs_normal": compare(normal, b_eval, ks)}
                           for c, ks in sorted(factors.items())},
        "successful_plan_no_clean_scene": {"factors": list(NO_CLEAN_SCENE), "variants": len({k[1] for k in plan}),
                                           "branch_vs_a": compare(a_eval, b_eval, plan),
                                           "branch_vs_normal": compare(normal, b_eval, plan)},
        "source": {"branch": rate(sum(b_source[k]["success"] for k in source), len(source)),
                   "branch_vs_a": compare(a_source, b_source, source),
                   "branch_vs_roundtrip": compare(roundtrip, b_source, source),
                   "first_calls_equal_arm_a": len(source), "first_call_apart_m": first_call_apart(b_source)},
        "call_level": {"branch": call_level(b_eval), "arm_a": call_level(a_eval)},
        "branch_apart": {"eval": apart(b_eval), "source": apart(b_source)},
        "median_future_abs_diff": {name: statistics.median(c["rescue"]["future_abs_diff"] for t in arm.values()
                                                           for c in t["inference_metadata"])
                                   for name, arm in (("branch", b_eval), ("arm_a", a_eval))},
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("eval", "eval_by_variant", "source", "branch_apart")}, indent=1))


if __name__ == "__main__":
    main()
