"""Analyse arm B as fixed in PROTOCOL.md.

Evaluation episodes (seeds 47 to 51 on the variants in variants_b.txt): arm B against arm A
(../fastwam_e7_checks/eval) and against normal (../fastwam_e7_rescue/normal), paired over episodes with the exact McNemar test
and with the variant as the unit (bootstrap over variants, exact sign-flip test), and by factor. Source
episodes: arm B against arm A and roundtrip (../fastwam_e7_checks/source), exact McNemar. Per call, the executed-chunk
difference against match distance for arm B next to arm A on the same episodes. Checks that the arms cover the
same episodes with the same scene and seed, that every arm B report ran the unperturbed future from 9d3abd9 and
that every first source call is at distance zero. Writes summary.json. Needs numpy and scipy.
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
sys.path.insert(0, str(RESULTS / "fastwam_e7_rescue"))
from analyze_checks import call_level  # noqa: E402
from analyze_rescue import EPISODE, mcnemar, trials, variant_level, wilson  # noqa: E402

SEEDS = (47, 48, 49, 50, 51)
REVISION = "9d3abd9"


def rate(k, n):
    return {"successes": k, "n": n, "wilson95": wilson(k, n)}


def compare(reference, arm, keys):
    """An arm against a reference on the same episodes: rescue counts reference failures the arm solves, break
    counts reference successes it fails."""
    failures = [k for k in keys if not reference[k]["success"]]
    successes = [k for k in keys if reference[k]["success"]]
    rescued = sum(arm[k]["success"] for k in failures)
    broken = sum(not arm[k]["success"] for k in successes)
    return {"reference": rate(len(successes), len(keys)), "arm": rate(sum(arm[k]["success"] for k in keys), len(keys)),
            "rescue": rate(rescued, len(failures)), "break": rate(broken, len(successes)),
            "mcnemar_p": mcnemar(rescued, broken)}


def load(folder, variants, expected):
    arm = trials(folder, variants)
    if set(arm) != expected:
        raise SystemExit(f"{folder} covers {len(set(arm) & expected)} of {len(expected)} episodes")
    return arm


def same_episodes(first, *others):
    for k in sorted(first):
        if any(first[k][f] != other[k][f] for other in others for f in EPISODE):
            raise SystemExit(f"episode {k} differs between the arms")


def check_arm_b(folder):
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        meta = report["config"]["run_metadata"]
        if ((meta["future"], meta["offset_steps"]) != ("unperturbed", 0)
                or not report["model"]["source_state"]["revision"].startswith(REVISION)):
            raise SystemExit(f"{path} is not an arm B run of PROTOCOL.md")


def future_difference(arm):
    return statistics.median(c["rescue"]["future_abs_diff"] for t in arm.values() for c in t["inference_metadata"])


def main():
    variants = {int(v) for v in (HERE / "variants_b.txt").read_text().split()}
    sources = json.loads((CHECKS / "sources.json").read_text())
    source_keys = {(int(re.match(r"seed(\d+)_", Path(p).name).group(1)), int(v))
                   for v, p in sources.items() if int(v) in variants}
    if len(source_keys) != len(variants):
        raise SystemExit(f"{len(source_keys)} source episodes for {len(variants)} variants")
    eval_keys = {(s, v) for s in SEEDS for v in variants}

    for folder in (HERE / "source/ood/unperturbed", HERE / "eval/ood/unperturbed"):
        check_arm_b(folder)
    b_source = load(HERE / "source/ood/unperturbed", variants, source_keys)
    a_source = load(CHECKS / "source/ood/rollout", variants, source_keys)
    roundtrip = load(CHECKS / "source/ood/roundtrip", variants, source_keys)
    b_eval = load(HERE / "eval/ood/unperturbed", variants, eval_keys)
    a_eval = load(CHECKS / "eval/ood/rollout", variants, eval_keys)
    normal = load(RESULTS / "fastwam_e7_rescue/normal", variants, eval_keys)
    same_episodes(b_source, a_source, roundtrip)
    same_episodes(b_eval, a_eval, normal)
    first_call = max(t["inference_metadata"][0]["rescue"]["distance_m"] for t in b_source.values())
    if first_call:
        raise SystemExit(f"a first source call of arm B is {first_call} m from its source state")

    keys, source = sorted(eval_keys), sorted(source_keys)
    factors, by_variant = defaultdict(list), defaultdict(list)
    for k in keys:
        factors[normal[k]["category"]].append(k)
        by_variant[k[1]].append(k)
    summary = {
        "variants": len(variants), "episodes": len(keys), "seeds": list(SEEDS),
        "revisions": {name: sorted({t["revision"] for t in arm.values()})
                      for name, arm in (("arm_b", b_eval), ("arm_a", a_eval), ("normal", normal))},
        "eval": {"b_vs_a": compare(a_eval, b_eval, keys), "b_vs_normal": compare(normal, b_eval, keys),
                 "a_vs_normal": compare(normal, a_eval, keys)},
        "eval_by_variant": {"b_vs_a": variant_level(a_eval, b_eval, by_variant),
                            "b_vs_normal": variant_level(normal, b_eval, by_variant)},
        "eval_by_factor": {c: {"b_vs_a": compare(a_eval, b_eval, ks), "b_vs_normal": compare(normal, b_eval, ks)}
                           for c, ks in sorted(factors.items())},
        "source": {"b_vs_a": compare(a_source, b_source, source), "b_vs_roundtrip": compare(roundtrip, b_source, source),
                   "first_call_max_distance_m": first_call},
        "call_level": {"arm_b": call_level(b_eval), "arm_a": call_level(a_eval)},
        "median_future_abs_diff": {"arm_b": future_difference(b_eval), "arm_a": future_difference(a_eval)},
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("eval", "eval_by_variant", "source", "median_future_abs_diff")}, indent=1))


if __name__ == "__main__":
    main()
