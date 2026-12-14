"""Analyse the scripted-future pilot as fixed in PROTOCOL.md.

Episodes: seeds 52 and 53 on the variants of sets.json under native, correct and wrong (runs/ood/<arm>), with
what happened in each from runs/outcomes.json. Per set (F fails under almost every seed, S succeeds under every
seed), correct and wrong against native on the subgoal (the task's first object placed) and on full task
success: paired over episodes with the exact McNemar test, and with the variant as the unit (bootstrap of the
success difference over variants, exact sign-flip test). Following: the wrong object placed, and the first object
the gripper holds. Checks that the arms cover the same episodes with the same scene and seed, from one revision
and one script. Writes summary.json.
"""

import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
sys.path.insert(0, str(RESULTS / "fastwam_e7_rescue"))
from analyze_rescue import BOOT, EPISODE, mcnemar, sign_flip_p, trials, wilson  # noqa: E402

SEEDS = (52, 53)
ARMS = ("native", "correct", "wrong")


def rate(k, n):
    return {"successes": k, "n": n, "wilson95": wilson(k, n)}


def by_variant(native, arm, keys):
    """With the variant as the unit: bootstrap of the success difference and the exact sign-flip test."""
    groups = defaultdict(list)
    for k in keys:
        groups[k[1]].append(k)
    cells = [(len(ks), sum(arm[k] for k in ks) - sum(native[k] for k in ks)) for ks in groups.values()]
    rng = random.Random(0)
    draws = []
    for _ in range(BOOT):
        n, difference = map(sum, zip(*rng.choices(cells, k=len(cells))))
        draws.append(difference / n)
    draws.sort()
    differences = [d for _, d in cells]
    return {"variants": len(cells), "bootstrap_draws": BOOT,
            "bootstrap95": (draws[int(0.025 * BOOT)], draws[int(0.975 * BOOT)]),
            "variants_lower": sum(d < 0 for d in differences), "variants_higher": sum(d > 0 for d in differences),
            "variants_equal": sum(d == 0 for d in differences), "sign_flip_p": sign_flip_p(differences)}


def compare(native, arm, keys):
    """An arm against native on the same episodes: rescue counts native failures the arm solves, break counts
    native successes it fails."""
    failures = [k for k in keys if not native[k]]
    successes = [k for k in keys if native[k]]
    rescued = sum(arm[k] for k in failures)
    broken = sum(not arm[k] for k in successes)
    return {"native": rate(len(successes), len(keys)), "arm": rate(sum(arm[k] for k in keys), len(keys)),
            "rescue": rate(rescued, len(failures)), "break": rate(broken, len(successes)),
            "mcnemar_p": mcnemar(rescued, broken), "by_variant": by_variant(native, arm, keys)}


def median(values):
    return statistics.median(values) if values else None


def first_held(row):
    held, scripted = row["first_held"], row["scripted"]
    if held is None:
        return "none"
    return {scripted["correct"]: "O", scripted["wrong"]: "W"}.get(held, "another")


def load(variants):
    """Trials and outcomes of every arm, keyed by (seed, variant), after the checks on the reports."""
    expected = {(s, v) for s in SEEDS for v in variants}
    arms, scripts = {}, set()
    for name in ARMS:
        folder = HERE / "runs/ood" / name
        for path in sorted(folder.glob("*.json")):
            meta = json.loads(path.read_text())["config"]["run_metadata"]
            if meta["future"] != name:
                raise SystemExit(f"{path} is not a {name} run")
            scripts.add(meta["script_sha256"])
        arms[name] = trials(folder, variants)
        if set(arms[name]) != expected:
            raise SystemExit(f"{folder} covers {len(set(arms[name]) & expected)} of {len(expected)} episodes")
    revisions = {t["revision"] for arm in arms.values() for t in arm.values()}
    if len(revisions) != 1 or len(scripts) != 1:
        raise SystemExit(f"the arms ran from revisions {sorted(revisions)} and scripts {sorted(scripts)}")
    for k in sorted(expected):
        if any(arms[name][k][f] != arms["native"][k][f] for name in ARMS for f in EPISODE):
            raise SystemExit(f"episode {k} differs between the arms")
    rows = json.loads((HERE / "runs/outcomes.json").read_text())
    outcomes = {name: {(r["seed"], r["variant"]): r for r in rows if r["arm"] == name} for name in ARMS}
    for name in ARMS:
        if set(outcomes[name]) != expected:
            raise SystemExit(f"outcomes.json lacks {name} episodes")
        for k, row in outcomes[name].items():
            if row["steps"] != arms[name][k]["policy_steps"] + arms[name][k]["warmup_steps"]:
                raise SystemExit(f"outcomes.json row {name} {k} is not of this episode")
    return arms, outcomes, revisions.pop(), scripts.pop()


def calls(arm, keys):
    """Per replaced call: how far the shown 32 steps bring the object toward its region."""
    shown = [c["scripted"] for k in keys for c in arm[k]["inference_metadata"] if c["scripted"]["replaced"]]
    episodes = [sum(c["scripted"]["replaced"] for c in arm[k]["inference_metadata"]) for k in keys]
    return {"replaced_calls": len(shown), "median_replaced_calls_per_episode": median(episodes),
            "median_shown_progress_m": median([c["shown"]["to_region_m"][0] - c["shown"]["to_region_m"][1]
                                               for c in shown]),
            "shown_placed": sum(c["shown"]["placed"] for c in shown),
            "median_future_abs_diff": median([c["future_abs_diff"] for c in shown]),
            "median_executed_action_abs_diff": median([c["action_abs_diff"]["executed"] for c in shown])}


def main():
    sets = json.loads((HERE / "sets.json").read_text())
    arms, outcomes, revision, script = load({v for vs in sets.values() for v in vs})
    subgoal = {name: {k: row["subgoal_step"] is not None for k, row in rows.items()}
               for name, rows in outcomes.items()}
    task = {name: {k: bool(t["success"]) for k, t in arm.items()} for name, arm in arms.items()}
    summary = {"seeds": list(SEEDS), "revision": revision, "script_sha256": script, "sets": {}}
    for name, variants in sets.items():
        keys = sorted((s, v) for s in SEEDS for v in variants)
        summary["sets"][name] = {
            "variants": variants, "episodes": len(keys),
            "subgoal": {arm: compare(subgoal["native"], subgoal[arm], keys) for arm in ARMS[1:]},
            "task": {arm: compare(task["native"], task[arm], keys) for arm in ARMS[1:]},
            "wrong_object_placed": {arm: rate(sum(outcomes[arm][k]["wrong_step"] is not None for k in keys),
                                              len(keys)) for arm in ARMS},
            "first_held": {arm: dict(Counter(first_held(outcomes[arm][k]) for k in keys)) for arm in ARMS},
            "median_subgoal_step": {arm: median([outcomes[arm][k]["subgoal_step"] for k in keys if subgoal[arm][k]])
                                    for arm in ARMS},
            "calls": {arm: calls(arms[arm], keys) for arm in ARMS[1:]},
        }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, result in summary["sets"].items():
        for measure in ("subgoal", "task"):
            for arm, c in result[measure].items():
                print(name, measure, arm, f"{c['arm']['successes']}/{c['arm']['n']}", "native",
                      f"{c['native']['successes']}/{c['native']['n']}", "rescue", c["rescue"]["successes"],
                      "break", c["break"]["successes"], "McNemar p", round(c["mcnemar_p"], 4),
                      "sign-flip p", round(c["by_variant"]["sign_flip_p"], 4))
        print(name, "wrong object placed", {a: r["successes"] for a, r in result["wrong_object_placed"].items()},
              "first held", result["first_held"])


if __name__ == "__main__":
    main()
