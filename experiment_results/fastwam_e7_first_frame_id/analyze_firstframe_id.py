"""Compare Fast-WAM's first_frame drop on ID and on OOD over seeds 42 to 46, as fixed in PROTOCOL.md.

ID is the 50 (task, initial state) units of the original libero_10 tasks: seed 42 from the earlier runs, seeds 43
to 46 from runs/ here. OOD is the 140 variants of E7.11, unchanged. Per arm: successes, the relative and absolute
drop with a bootstrap interval over units, exact sign-flip over units. Between arms: the OOD minus ID drop, each
arm resampled on its own, also with ID weighted to the OOD task mix. Writes summary.json.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
sys.path.insert(0, str(RESULTS / "fastwam_e7_validity"))
from analyze_validity import compare, sign_flip_p  # noqa: E402

REVISION = "2f3855f"
SEEDS = tuple(range(42, 47))
BOOT = 10_000
CONDITIONS = ("idm", "first_frame")
FOLDERS = {
    ("id", "idm"): (RESULTS / "fastwam_e7_normal/id/normal", HERE / "runs/id/normal"),
    ("id", "first_frame"): (RESULTS / "fastwam_e7_first_frame/runs/id/first_frame", HERE / "runs/id/first_frame"),
    ("ood", "idm"): (RESULTS / "fastwam_e7_seeds/ood/normal",),
    ("ood", "first_frame"): (RESULTS / "fastwam_e7_first_frame/runs/ood/first_frame",),
}


def load(arm, condition):
    """Episodes keyed by (seed, unit). A unit is a variant on OOD and a (task, initial state) on ID."""
    out, checkpoints = {}, set()
    for folder in FOLDERS[arm, condition]:
        for path in sorted(folder.glob("*.json")):
            report = json.loads(path.read_text())
            state = report["model"]["source_state"]
            if not report.get("completed") or report["config"]["inference_options"] != {"condition": condition}:
                raise SystemExit(f"{path} did not complete or did not run under {condition}")
            if HERE in folder.parents and (state["dirty"] or not state["revision"].startswith(REVISION)):
                raise SystemExit(f"{path} is from a dirty checkout or not from {REVISION}")
            checkpoints.add(report["config"]["run_metadata"]["checkpoint_sha256"])
            for t in report["trials"]:
                key = report["config"]["seed"], (t["task_id"], t["trial_index"]) if arm == "id" else t["task_id"]
                if key in out:
                    raise SystemExit(f"{key} appears twice under {arm} {condition}")
                out[key] = t
    if len(checkpoints) != 1:
        raise SystemExit(f"{arm} {condition}: the reports name {len(checkpoints)} checkpoints")
    return out


def drop(counts, episodes, index):
    """Relative and absolute drop of first_frame against idm, and the same for every resample in index."""
    def both(sums):
        lost = sums[..., 0] - sums[..., 1]
        return np.stack([lost / sums[..., 0], lost / episodes])
    return both(counts.sum(axis=0)), both(counts[index].sum(axis=1))


def interval(point, draws):
    low, high = np.percentile(draws, [2.5, 97.5], axis=1)
    return {name: {"value": float(point[i]), "ci95": [float(low[i]), float(high[i])]}
            for i, name in enumerate(("relative_drop", "absolute_drop"))}


def arm_summary(arm, task_of, rng):
    runs = {c: load(arm, c) for c in CONDITIONS}
    units = sorted({u for _, u in runs["idm"]})
    keys = [(s, u) for s in SEEDS for u in units]
    if any(set(r) != set(keys) for r in runs.values()):
        raise SystemExit(f"{arm}: the conditions do not both cover seeds {SEEDS[0]} to {SEEDS[-1]} of every unit")
    counts = np.array([[sum(runs[c][s, u]["success"] for s in SEEDS) for c in CONDITIONS] for u in units])
    episodes = len(keys)
    tasks = [task_of(u, runs["idm"][SEEDS[0], u]) for u in units]
    point, draws = drop(counts, episodes, rng.integers(0, len(units), (BOOT, len(units))))
    differences = (counts[:, 1] - counts[:, 0]).tolist()
    summary = {
        "units": len(units), "episodes": episodes, "idm": int(counts[:, 0].sum()),
        "first_frame": int(counts[:, 1].sum()), **interval(point, draws),
        "pairs": compare(runs["idm"], runs["first_frame"], keys),
        "by_unit": {"higher": sum(d > 0 for d in differences), "lower": sum(d < 0 for d in differences),
                    "equal": differences.count(0), "sign_flip_p": sign_flip_p(differences)},
        "by_seed": {s: {c: sum(runs[c][s, u]["success"] for u in units) for c in CONDITIONS} for s in SEEDS},
        "by_task": {t: {"units": tasks.count(t), "episodes": tasks.count(t) * len(SEEDS),
                        **{c: int(counts[[x == t for x in tasks], i].sum()) for i, c in enumerate(CONDITIONS)}}
                    for t in sorted(set(tasks))},
    }
    return summary, counts, tasks, (point, draws)


def main():
    rng = np.random.default_rng(0)
    names = {}
    summary = {"seeds": list(SEEDS)}

    def id_task(unit, trial):
        names[unit[0]] = trial["name"]
        return unit[0]

    def ood_task(unit, trial):
        hits = [task for task, name in names.items() if trial["name"].startswith(name)]
        if len(hits) != 1:
            raise SystemExit(f"variant {unit} ({trial['name']}) matches {len(hits)} original tasks")
        return hits[0]

    summary["id"], id_counts, id_tasks, (id_point, id_draws) = arm_summary("id", id_task, rng)
    summary["ood"], _, ood_tasks, (ood_point, ood_draws) = arm_summary("ood", ood_task, rng)
    summary["ood_minus_id"] = interval(ood_point - id_point, ood_draws - id_draws)

    # ID weighted to the OOD task mix: every ID unit counts as often as its task has OOD variants, and the
    # resampling keeps each task's number of initial states.
    share = Counter(ood_tasks)
    weights = np.array([share[t] for t in id_tasks])
    by_task = np.array([[i for i, t in enumerate(id_tasks) if t == task] for task in sorted(set(id_tasks))])
    picks = rng.integers(0, by_task.shape[1], (BOOT, *by_task.shape))
    index = np.take_along_axis(np.broadcast_to(by_task, picks.shape), picks, axis=2).reshape(BOOT, -1)
    point, draws = drop(id_counts * weights[:, None], weights.sum() * len(SEEDS), index)
    summary["id_at_ood_task_mix"] = {"ood_variants_per_task": dict(sorted(share.items())), **interval(point, draws),
                                     "ood_minus_id": interval(ood_point - point, ood_draws - draws)}

    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
