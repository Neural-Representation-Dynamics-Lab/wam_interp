"""Analyse the mug grasp rerun as fixed in PROTOCOL.md.

Episodes: seeds 54 and 55 on the plate variants of sets.json under three arms, each with what happened in it from
its outcomes.json: native (runs/native), the correct future with the pilot's grasp opposite the handle
(runs/opposite, the pilot's revision and script) and with the grasp beside the handle (runs/beside). Per set, on
the subgoal (the white mug placed) and on full task success: each scripted arm against native, and beside against
opposite, paired over episodes (exact McNemar) and with the variant as the unit (bootstrap of the success
difference over variants, exact sign-flip test). Next to it, the pilot's native and correct arms (seeds 52 and 53)
on the same variants. Checks that the arms cover the same episodes with the same scene and seed, and which
revision and script each ran from. Writes summary.json.
"""

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
PILOT = RESULTS / "fastwam_e7_arm_b"
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(RESULTS / "fastwam_e7_rescue"))
from analyze_rescue import EPISODE, trials  # noqa: E402
from analyze_scripted import calls, compare, first_held, median, rate  # noqa: E402

SEEDS, PILOT_SEEDS = (54, 55), (52, 53)
# arm: (output folder, future the runner was given)
ARMS = {"native": ("runs/native", "native"), "opposite": ("runs/opposite", "correct"),
        "beside": ("runs/beside", "correct")}
OPPOSITE_REVISION = "6c3a97e"
OPPOSITE_SCRIPT = "e2842096"


def load_arm(root, future, variants, seeds):
    """Trials and outcomes of one arm keyed by (seed, variant), with its revision and script."""
    folder = root / "ood" / future
    scripts = set()
    for path in sorted(folder.glob("*.json")):
        meta = json.loads(path.read_text())["config"]["run_metadata"]
        if meta["future"] != future:
            raise SystemExit(f"{path} is not a {future} run")
        scripts.add(meta["script_sha256"])
    expected = {(s, v) for s in seeds for v in variants}
    arm = trials(folder, variants)
    if set(arm) != expected:
        raise SystemExit(f"{folder} covers {len(set(arm) & expected)} of {len(expected)} episodes")
    revisions = {t["revision"] for t in arm.values()}
    if len(revisions) != 1 or len(scripts) != 1:
        raise SystemExit(f"{folder} ran from revisions {sorted(revisions)} and scripts {sorted(scripts)}")
    rows = [r for r in json.loads((root / "outcomes.json").read_text()) if r["arm"] == future]
    outcomes = {(r["seed"], r["variant"]): r for r in rows if (r["seed"], r["variant"]) in expected}
    if set(outcomes) != expected:
        raise SystemExit(f"{root}/outcomes.json lacks {future} episodes")
    for k, row in outcomes.items():
        if row["steps"] != arm[k]["policy_steps"] + arm[k]["warmup_steps"]:
            raise SystemExit(f"{root}/outcomes.json row {future} {k} is not of this episode")
    return arm, outcomes, revisions.pop(), scripts.pop()


def load(variants):
    arms, outcomes, revisions, scripts = {}, {}, {}, {}
    for name, (folder, future) in ARMS.items():
        arms[name], outcomes[name], revisions[name], scripts[name] = load_arm(HERE / folder, future, variants, SEEDS)
    for k in arms["native"]:
        if any(arms[name][k][f] != arms["native"][k][f] for name in ARMS for f in EPISODE):
            raise SystemExit(f"episode {k} differs between the arms")
    if not (revisions["opposite"].startswith(OPPOSITE_REVISION) and scripts["opposite"].startswith(OPPOSITE_SCRIPT)):
        raise SystemExit(f"opposite ran from {revisions['opposite']} and script {scripts['opposite']}, not the pilot's")
    if revisions["beside"] != revisions["native"] or scripts["beside"] != scripts["native"]:
        raise SystemExit("native and beside ran from different revisions or scripts")
    if revisions["beside"] == revisions["opposite"] or scripts["beside"] == scripts["opposite"]:
        raise SystemExit("beside ran from the pilot's revision or script")
    return arms, outcomes, revisions, scripts


def pilot(variants):
    """The pilot's native and correct arms on these variants, seeds 52 and 53."""
    out = {}
    for name in ("native", "correct"):
        arm, outcomes, _, _ = load_arm(PILOT / "runs", name, variants, PILOT_SEEDS)
        out[name] = {"subgoal": {k: r["subgoal_step"] is not None for k, r in outcomes.items()},
                     "task": {k: bool(t["success"]) for k, t in arm.items()}}
    return out


def main():
    sets = json.loads((HERE / "sets.json").read_text())
    variants = {v for vs in sets.values() for v in vs}
    arms, outcomes, revisions, scripts = load(variants)
    piloted = {v for vs in json.loads((PILOT / "sets.json").read_text()).values() for v in vs}
    before = pilot(variants & piloted)
    subgoal = {name: {k: row["subgoal_step"] is not None for k, row in rows.items()}
               for name, rows in outcomes.items()}
    task = {name: {k: bool(t["success"]) for k, t in arm.items()} for name, arm in arms.items()}
    measures = {"subgoal": subgoal, "task": task}
    summary = {"seeds": list(SEEDS), "revisions": revisions, "script_sha256": scripts, "sets": {}}
    for name, members in sets.items():
        keys = sorted((s, v) for s in SEEDS for v in members)
        old = sorted(k for k in before["native"]["task"] if k[1] in members)
        summary["sets"][name] = {
            "variants": members, "episodes": len(keys),
            **{measure: {"opposite": compare(values["native"], values["opposite"], keys),
                         "beside": compare(values["native"], values["beside"], keys),
                         "beside_vs_opposite": compare(values["opposite"], values["beside"], keys)}
               for measure, values in measures.items()},
            "pilot": {"variants": sorted({k[1] for k in old}), "seeds": list(PILOT_SEEDS),
                      **{measure: {arm: rate(sum(before[arm][measure][k] for k in old), len(old))
                                   for arm in ("native", "correct")} for measure in ("subgoal", "task")}},
            "first_held": {arm: dict(Counter(first_held(outcomes[arm][k]) for k in keys)) for arm in ARMS},
            "median_subgoal_step": {arm: median([outcomes[arm][k]["subgoal_step"] for k in keys if subgoal[arm][k]])
                                    for arm in ARMS},
            "calls": {arm: calls(arms[arm], keys) for arm in ("opposite", "beside")},
        }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, result in summary["sets"].items():
        for measure in ("subgoal", "task"):
            for comparison, c in result[measure].items():
                print(name, measure, comparison, f"{c['arm']['successes']}/{c['arm']['n']}", "against",
                      f"{c['native']['successes']}/{c['native']['n']}", "up", c["rescue"]["successes"],
                      "down", c["break"]["successes"], "McNemar p", round(c["mcnemar_p"], 4),
                      "variants up/down/equal", c["by_variant"]["variants_higher"], c["by_variant"]["variants_lower"],
                      c["by_variant"]["variants_equal"], "sign-flip p", round(c["by_variant"]["sign_flip_p"], 4))
            p = result["pilot"][measure]
            print(name, measure, "pilot", {arm: f"{r['successes']}/{r['n']}" for arm, r in p.items()})
        print(name, "first held", result["first_held"])


if __name__ == "__main__":
    main()
