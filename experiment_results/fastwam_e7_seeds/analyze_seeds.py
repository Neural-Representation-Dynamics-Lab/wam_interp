"""Fast-WAM normal on the 140 E7 OOD variants under seeds 42 to 46.

Reads ood/normal/*.json and the original seed 42 run in ../fastwam_e7_normal. Checks that every report
completed at the expected revision, that each variant keeps its scene (initial state, instruction,
factor, level) across seeds and that the seed 42 rerun repeats the original episode by episode.
Writes summary.json: success per seed, per-variant success counts, the variants by how many
of the five seeds solved them, and for every variant that failed at least once the seeds whose
successful rollout can serve as its correct future. Standard library only.
"""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "fasterwam_e7_pilot"
sys.path.insert(0, str(PILOT))
from analyze import wilson  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
REVISION = "b0ba9de"
SCENE = ("initial_state_index", "instruction", "category", "difficulty_level", "name")
OUTCOME = ("success", "policy_steps", "inference_calls", "termination_reason", "seed")


def load(folder, check_revision):
    runs = defaultdict(dict)
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        if not report.get("completed"):
            raise SystemExit(f"{path} did not complete")
        seed = report["config"]["seed"]
        if check_revision:
            state = report["model"]["source_state"]
            if state["dirty"] or not state["revision"].startswith(REVISION):
                raise SystemExit(f"{path} ran at {state['revision']} dirty={state['dirty']}")
        for t in report["trials"]:
            if t["task_id"] in runs[seed]:
                raise SystemExit(f"variant {t['task_id']} appears twice under seed {seed}")
            runs[seed][t["task_id"]] = t
    return runs


def binomial_counts(p, n, total):
    return [round(total * math.comb(n, k) * p ** k * (1 - p) ** (n - k), 1) for k in range(n + 1)]


def main():
    runs = load(HERE / "ood/normal", check_revision=True)
    if sorted(runs) != list(SEEDS):
        raise SystemExit(f"seeds {sorted(runs)}")
    variants = sorted(runs[SEEDS[0]])
    if len(variants) != 140 or any(sorted(runs[s]) != variants for s in SEEDS):
        raise SystemExit("the seeds cover different variants")
    for v in variants:
        first = runs[SEEDS[0]][v]
        if any(runs[s][v][f] != first[f] for s in SEEDS for f in SCENE):
            raise SystemExit(f"variant {v} changes scene across seeds")
        for s in SEEDS:
            if runs[s][v]["seed"] != s + v * 1000003 + runs[s][v]["trial_index"]:
                raise SystemExit(f"variant {v} seed {s} has episode seed {runs[s][v]['seed']}")

    original = load(HERE.parent / "fastwam_e7_normal/ood/normal", check_revision=False)[42]
    rerun_diff = [v for v in variants
                  if any(original[v][f] != runs[42][v][f] for f in OUTCOME + SCENE)]

    solved = {v: [s for s in SEEDS if runs[s][v]["success"]] for v in variants}
    k_total = sum(len(x) for x in solved.values())
    n_total = len(variants) * len(SEEDS)
    pooled = k_total / n_total

    per_seed = {str(s): {"successes": sum(t["success"] for t in runs[s].values()), "n": len(variants)}
                for s in SEEDS}
    distribution = Counter(len(solved[v]) for v in variants)

    factors = defaultdict(list)
    for v in variants:
        factors[runs[42][v]["category"]].append(v)
    by_factor = {}
    for category, vs in sorted(factors.items()):
        k = sum(len(solved[v]) for v in vs)
        by_factor[category] = {
            "successes": k, "n": len(vs) * len(SEEDS), "wilson95": wilson(k, len(vs) * len(SEEDS)),
            "per_seed": [sum(runs[s][v]["success"] for v in vs) for s in SEEDS],
            "variants_by_seeds_solved": {str(i): sum(len(solved[v]) == i for v in vs)
                                         for i in range(len(SEEDS) + 1)},
        }

    failing = []
    for v in variants:
        if len(solved[v]) == len(SEEDS):
            continue
        t = runs[42][v]
        failing.append({
            "variant": v, "category": t["category"], "level": t["difficulty_level"], "base_task": t["name"],
            "initial_state_index": t["initial_state_index"],
            "failed_seeds": [s for s in SEEDS if s not in solved[v]], "solved_seeds": solved[v],
            "source_rollouts": [f"seed{s}_{v}_0.npz" for s in solved[v]],
            "failed_at_original_seed42": not original[v]["success"],
        })

    seed42_failures = [v for v in variants if not original[v]["success"]]
    summary = {
        "seeds": list(SEEDS), "revision": REVISION, "variants": len(variants),
        "seed42_rerun_differs_from_original": rerun_diff,
        "per_seed": per_seed,
        "pooled": {"successes": k_total, "n": n_total, "wilson95": wilson(k_total, n_total)},
        "variants_by_seeds_solved": {str(i): distribution[i] for i in range(len(SEEDS) + 1)},
        "expected_if_every_variant_had_the_pooled_rate": binomial_counts(pooled, len(SEEDS), len(variants)),
        "by_factor": by_factor,
        "seed42_failures": {
            "n": len(seed42_failures),
            "by_later_successes": {str(i): sum(len([s for s in solved[v] if s != 42]) == i
                                               for v in seed42_failures) for i in range(len(SEEDS))},
        },
        "failing_variants": {
            "n": len(failing),
            "with_successful_rollout": sum(bool(f["solved_seeds"]) for f in failing),
            "never_solved": [f["variant"] for f in failing if not f["solved_seeds"]],
        },
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (HERE / "failing.json").write_text(json.dumps(failing, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("seed42_rerun_differs_from_original", "per_seed", "pooled",
                                              "variants_by_seeds_solved",
                                              "expected_if_every_variant_had_the_pooled_rate",
                                              "seed42_failures", "failing_variants")}, indent=1))


if __name__ == "__main__":
    main()
