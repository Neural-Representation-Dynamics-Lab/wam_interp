"""Analyse the moka pot runs as fixed in PROTOCOL.md.

Episodes: seeds 56 and 57 on the variants of sets.json under native (runs/native) and correct (runs/correct),
each with what happened in it from its outcomes.json (outcomes_moka.py). Per set, on full task success and on the
subgoal (moka_pot_1 on the stove): correct against native, paired over episodes (exact McNemar) and with the
variant as the unit (bootstrap of the success difference over variants, exact sign-flip test). Following: in how
many episodes the window opened, the replaced calls, the first pinch of moka_pot_1 and steps to success; next to
it, Fast-WAM's normal runs of seeds 42 to 51 on the same variants. Checks that both arms cover the same episodes
with the same scene and seed from one revision and script, and that every correct episode's actions before its
first replaced call equal native's bitwise. Writes summary.json.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
PILOT = RESULTS / "fastwam_e7_arm_b"
NORMAL = (RESULTS / "fastwam_e7_seeds/ood/normal", RESULTS / "fastwam_e7_rescue/normal")
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(RESULTS / "fastwam_e7_rescue"))
from analyze_rescue import EPISODE, trials  # noqa: E402
from analyze_scripted import calls, compare, median  # noqa: E402

SEEDS = (56, 57)
ARMS = ("native", "correct")
REVISION, SCRIPT = "9a02648", "65ea6287"
EXECUTED = 10


def load_arm(name, variants):
    """Trials and outcomes of one arm keyed by (seed, variant), with its revision and script."""
    root = HERE / "runs" / name
    folder = root / "ood" / name
    scripts = set()
    for path in sorted(folder.glob("*.json")):
        meta = json.loads(path.read_text())["config"]["run_metadata"]
        if meta["future"] != name:
            raise SystemExit(f"{path} is not a {name} run")
        scripts.add(meta["script_sha256"])
    expected = {(s, v) for s in SEEDS for v in variants}
    arm = trials(folder, variants)
    if set(arm) != expected:
        raise SystemExit(f"{folder} covers {len(set(arm) & expected)} of {len(expected)} episodes")
    revisions = {t["revision"] for t in arm.values()}
    if len(revisions) != 1 or len(scripts) != 1:
        raise SystemExit(f"{folder} ran from revisions {sorted(revisions)} and scripts {sorted(scripts)}")
    rows = [r for r in json.loads((root / "outcomes.json").read_text()) if r["arm"] == name]
    outcomes = {(r["seed"], r["variant"]): r for r in rows if (r["seed"], r["variant"]) in expected}
    if set(outcomes) != expected:
        raise SystemExit(f"{root}/outcomes.json lacks {name} episodes")
    for k, row in outcomes.items():
        if row["steps"] != arm[k]["policy_steps"] + arm[k]["warmup_steps"]:
            raise SystemExit(f"{root}/outcomes.json row {name} {k} is not of this episode")
    return arm, outcomes, revisions.pop(), scripts.pop()


def first_replaced(t):
    return next((i for i, c in enumerate(t["inference_metadata"]) if c["scripted"]["replaced"]), None)


def same_before_window(native, correct):
    """Episodes whose actions before the first replaced call differ from native's (all of them if none was)."""
    differ = []
    for k, t in correct.items():
        rollouts = [HERE / "runs" / arm / "ood" / arm / "rollouts" / f"seed{k[0]}_{k[1]}_0.npz" for arm in ARMS]
        a, b = (np.load(path) for path in rollouts)
        i = first_replaced(t)
        if i is None:
            if not all(np.array_equal(a[f], b[f]) for f in ("actions", "states")):
                differ.append(k)
            continue
        cut = t["warmup_steps"] + EXECUTED * i
        if not np.array_equal(a["actions"][:cut], b["actions"][:cut]):
            differ.append(k)
    return differ


def normal_runs(variants):
    """Fast-WAM's normal runs, seeds 42 to 51: successes and runs per variant."""
    out = defaultdict(dict)
    for path in sorted(path for folder in NORMAL for path in folder.glob("*.json")):
        report = json.loads(path.read_text())
        if report.get("benchmark") != "libero_plus":
            continue
        for t in report["trials"]:
            if t["task_id"] in variants:
                out[t["task_id"]][report["config"]["seed"]] = bool(t["success"])
    return {v: [sum(out[v].values()), len(out[v])] for v in sorted(variants)}


def main():
    sets = json.loads((HERE / "sets.json").read_text())
    variants = {v for vs in sets.values() for v in vs}
    arms, outcomes, revisions, scripts = {}, {}, {}, {}
    for name in ARMS:
        arms[name], outcomes[name], revisions[name], scripts[name] = load_arm(name, variants)
    for k in arms["native"]:
        if any(arms["correct"][k][f] != arms["native"][k][f] for f in EPISODE):
            raise SystemExit(f"episode {k} differs between the arms")
    if len(set(revisions.values())) != 1 or len(set(scripts.values())) != 1:
        raise SystemExit(f"the arms ran from {revisions} and scripts {scripts}")
    if not (revisions["native"].startswith(REVISION) and scripts["native"].startswith(SCRIPT)):
        raise SystemExit(f"ran from {revisions['native']} and script {scripts['native']}, not the protocol's")
    differ = same_before_window(arms["native"], arms["correct"])
    if differ:
        raise SystemExit(f"correct differs from native before its first replaced call in {differ}")

    task = {name: {k: bool(t["success"]) for k, t in arm.items()} for name, arm in arms.items()}
    subgoal = {name: {k: row["subgoal_step"] is not None for k, row in rows.items()}
               for name, rows in outcomes.items()}
    summary = {"seeds": list(SEEDS), "revision": revisions["native"], "script_sha256": scripts["native"],
               "same_before_window": True, "sets": {}}
    for name, members in sets.items():
        keys = sorted((s, v) for s in SEEDS for v in members)
        opened = [k for k in keys if first_replaced(arms["correct"][k]) is not None]
        summary["sets"][name] = {
            "variants": members, "episodes": len(keys),
            "task": compare(task["native"], task["correct"], keys),
            "subgoal": compare(subgoal["native"], subgoal["correct"], keys),
            "per_episode": {f"{s} {v}": {arm: [int(task[arm][(s, v)]), int(subgoal[arm][(s, v)])] for arm in ARMS}
                            for s, v in keys},
            "first_step_reached": {arm: sum(outcomes[arm][k]["first_step"] is not None for k in keys)
                                   for arm in ARMS},
            "window_opened": len(opened),
            "median_window_call_step": median([arms["correct"][k]["warmup_steps"]
                                               + EXECUTED * first_replaced(arms["correct"][k]) for k in opened]),
            "calls": calls(arms["correct"], keys),
            "pinch": {arm: {"pinched": sum(outcomes[arm][k]["pinch_step"] is not None for k in keys),
                            "on_handle": sum(bool(outcomes[arm][k]["pinch_on_handle"]) for k in keys)}
                      for arm in ARMS},
            "median_success_step": {arm: median([outcomes[arm][k]["subgoal_step"] for k in keys if task[arm][k]])
                                    for arm in ARMS},
            "normal_seeds_42_to_51": normal_runs(set(members)),
        }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, result in summary["sets"].items():
        for measure in ("task", "subgoal"):
            c = result[measure]
            print(name, measure, f"correct {c['arm']['successes']}/{c['arm']['n']}",
                  f"native {c['native']['successes']}/{c['native']['n']}", "up", c["rescue"]["successes"],
                  "down", c["break"]["successes"], "McNemar p", round(c["mcnemar_p"], 4),
                  "variants up/down/equal", c["by_variant"]["variants_higher"], c["by_variant"]["variants_lower"],
                  c["by_variant"]["variants_equal"], "bootstrap", c["by_variant"]["bootstrap95"],
                  "sign-flip p", round(c["by_variant"]["sign_flip_p"], 4))
        print(name, "window opened", result["window_opened"], "of", result["episodes"],
              "first step reached", result["first_step_reached"], "pinch", result["pinch"])
        print(name, "per episode (task, subgoal)", result["per_episode"])


if __name__ == "__main__":
    main()
