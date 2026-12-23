"""After the fact, not in PROTOCOL.md: tables that go with summary.json.

Per task and per OOD factor for the six conditions; OOD minus ID with each arm on its own bank (the ID bank on ID
and the OOD bank on OOD), which is how first_frame's own change arises; the size of the change the injection
runs stored; and the counts recomputed without analyze_change.py's loader. Writes posthoc_summary.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
sys.path[:0] = [str(RESULTS / "fastwam_e7_first_frame_id"), str(RESULTS / "fastwam_e7_validity")]
import analyze_firstframe_id as base  # noqa: E402

INJECTIONS = ("inject_oodbank", "inject_idbank", "seq_oodbank", "seq_idbank")
CONDITIONS = ("idm", "first_frame", *INJECTIONS)
SEEDS, BOOT = base.SEEDS, base.BOOT


def unit(arm, trial):
    return (trial["task_id"], trial["trial_index"]) if arm == "id" else trial["task_id"]


def injected(arm, name):
    out = {}
    for path in sorted((HERE / "runs" / arm / name).glob("*.json")):
        report = json.loads(path.read_text())
        for t in report["trials"]:
            out[report["config"]["seed"], unit(arm, t)] = t
    return out


def interval(point, draws):
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"value": float(point), "ci95": [float(low), float(high)]}


def main():
    rng = np.random.default_rng(1)
    runs = {arm: {**{c: base.load(arm, c) for c in CONDITIONS[:2]}, **{c: injected(arm, c) for c in INJECTIONS}}
            for arm in ("id", "ood")}
    units = {arm: sorted({u for _, u in runs[arm]["idm"]}) for arm in runs}
    counts = {arm: np.array([[sum(runs[arm][c][s, u]["success"] for s in SEEDS) for c in CONDITIONS]
                             for u in units[arm]]) for arm in runs}
    summary = {"successes": {arm: dict(zip(CONDITIONS, counts[arm].sum(axis=0).tolist())) for arm in runs}}

    names = {u[0]: runs["id"]["idm"][SEEDS[0], u]["name"] for u in units["id"]}
    task = {"id": [u[0] for u in units["id"]],
            "ood": [next(t for t, n in names.items() if runs["ood"]["idm"][SEEDS[0], u]["name"].startswith(n))
                    for u in units["ood"]]}
    factor = [runs["ood"]["idm"][SEEDS[0], u]["category"] for u in units["ood"]]

    def table(arm, labels):
        return {str(label): {"episodes": labels.count(label) * len(SEEDS),
                             **dict(zip(CONDITIONS, counts[arm][[x == label for x in labels]].sum(axis=0).tolist()))}
                for label in sorted(set(labels))}

    summary["by_task"] = {arm: table(arm, task[arm]) for arm in runs}
    summary["task_names"] = {str(t): n for t, n in sorted(names.items())}
    summary["ood_by_factor"] = table("ood", factor)

    # Each arm on its own bank: columns idm, first_frame, the arm's bank drawn independently, the arm's bank replayed.
    own = {"id": [0, 1, 3, 5], "ood": [0, 1, 2, 4]}
    point, draws = {}, {}
    for arm in runs:
        c = counts[arm][:, own[arm]]
        index = rng.integers(0, len(c), (BOOT, len(c)))
        sums, resampled = c.sum(axis=0), c[index].sum(axis=1)
        point[arm] = (sums[0] - sums[1:]) / sums[0]
        draws[arm] = (resampled[:, :1] - resampled[:, 1:]) / resampled[:, :1]
    gap, gap_draws = point["ood"] - point["id"], draws["ood"] - draws["id"]
    summary["ood_minus_id_own_bank"] = {
        "first_frame": interval(gap[0], gap_draws[:, 0]),
        **{name: {"ood_minus_id": interval(gap[i], gap_draws[:, i]),
                  "first_frame_gap_minus_this": interval(gap[0] - gap[i], gap_draws[:, 0] - gap_draws[:, i])}
           for i, name in ((1, "inject"), (2, "seq"))}}

    # The injection runs store which bank entry each call took. Rebuild the banks in the order of load_bank in
    # scripts/e7_fastwam_action_change.py and look the entries up.
    banks = {}
    for arm in runs:
        episodes = {}
        for path in sorted((HERE / "runs" / arm / "record").glob("*.json")):
            report = json.loads(path.read_text())
            for t in report["trials"]:
                calls = [call["first_frame_change"] for call in t["inference_metadata"]]
                if calls:
                    episodes[report["config"]["seed"], t["task_id"], t["trial_index"]] = t["success"], np.array(calls)
        ordered = [episodes[key] for key in sorted(episodes)]
        banks[arm] = {"flat": np.concatenate([c for _, c in ordered]), "solved": [c for s, c in ordered if s]}
    sizes = {}
    for arm in runs:
        for name in INJECTIONS:
            bank = banks[name.split("_")[1][:-4]]
            draws_ = [call["injected_change"] for t in runs[arm][name].values() for call in t["inference_metadata"]]
            changes = np.abs(np.array([bank["flat"][d["bank_index"]] if "bank_index" in d
                                       else bank["solved"][d["bank_episode"]][d["bank_call"]] for d in draws_]))
            sizes[f"{arm} {name}"] = {"calls": len(draws_), "mean_abs": float(changes.mean()),
                                      "mean_abs_gripper": float(changes[:, :, -1].mean())}
    summary["injected_change"] = sizes
    summary["bank"] = {arm: {"episodes_solved": len(b["solved"]), "calls": len(b["flat"]),
                             "calls_in_solved": int(sum(len(c) for c in b["solved"]))} for arm, b in banks.items()}

    summary["steps_when_both_solve"] = {
        arm: {name: {"episodes": len(both), "idm_median": float(np.median([runs[arm]["idm"][k]["policy_steps"] for k in both])),
                     "median": float(np.median([runs[arm][name][k]["policy_steps"] for k in both]))}
              for name in CONDITIONS[1:]
              for both in [[k for k in runs[arm]["idm"] if runs[arm]["idm"][k]["success"] and runs[arm][name][k]["success"]]]}
        for arm in runs}

    (HERE / "posthoc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
