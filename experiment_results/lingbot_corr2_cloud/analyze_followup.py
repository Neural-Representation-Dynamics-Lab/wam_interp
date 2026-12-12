"""CPU follow-up for the 69 LingBot-VA captures. See README.md for inputs and estimands."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import ood
import posthoc
from corr2 import goal, stats, traj, vlm
from corr2.load import grid
from corr2.run import passing_questions

HERE = Path(__file__).resolve().parent
METRICS = ("imag_sim", "nearest_sim", "advantage", "imag_tracked", "sim_minus_tracked",
           "tracker_vs_sim", "partner_sim", "partner_advantage")


def load_sample(root, name, expected):
    episodes_dir = root / f"{name}_eps"
    measures_dir = root / f"an-{name}" / "measures"
    for directory, suffix in ((episodes_dir, "json"), (episodes_dir, "npz"), (measures_dir, "npz")):
        if {p.stem for p in directory.glob(f"*.{suffix}")} != expected:
            raise ValueError(f"Unexpected set of {suffix} files in {directory}")
    episodes, measures = ood.load(episodes_dir, measures_dir)
    suite = "libero_plus" if name == "ood" else "libero_10"
    for ep in episodes:
        meta = ep.meta
        stem = f"{suite}_t{meta['task_id']:02d}_i{meta['init_id']:02d}_s{meta['seed']}"
        if (ep.stem != stem or ep.suite != suite or meta["model"] != "lingbot_va"
                or meta["replan_steps"] != 16 or ep.cam["W"] != 128 or ep.cam["H"] != 128):
            raise ValueError(f"Unexpected episode metadata for {ep.stem}")
    if len({ep.cluster for ep in episodes}) != len(episodes):
        raise ValueError("This analysis expects one seed per cluster")
    return episodes, measures


def interval_errors(episodes, measures):
    others = ood.pools(episodes, "other")
    partners = ood.pools(episodes, "partner")
    rows = {}
    for ep in episodes:
        measured = measures[ep.stem]
        ends = grid(ep)
        values = []
        for chunk in range(1, len(ep.t0)):
            ts, truth, pred, _ = traj.predictions(ep, measured, others[ep.stem], chunk)
            partner = traj.predictions(ep, measured, partners[ep.stem], chunk)[2]["nearest"]
            tracked = measured["tr_real"][chunk, ends[chunk], 0]
            quality = np.linalg.norm(tracked - truth, axis=1).max()
            imag = traj.ade(ts, pred["imag"], truth)[0]
            nearest = traj.ade(ts, pred["nearest"], truth)[0]
            single = traj.ade(ts, partner, truth)[0]
            tracked_error = traj.ade(ts, pred["imag"], tracked)[0]
            tracker_error = traj.ade(ts, tracked, truth)[0]
            values.append([quality, imag, nearest, nearest - imag, tracked_error,
                           imag - tracked_error, tracker_error, single, single - imag])
        rows[ep.stem] = np.asarray(values)
        if not values or not np.isfinite(rows[ep.stem]).all():
            raise ValueError(f"Missing or nonfinite intervals for {ep.stem}")
    return rows


def select(episodes, rows, threshold, excluded=False):
    kept, means, n = [], [], 0
    for ep in episodes:
        values = rows[ep.stem]
        include = values[:, 0] <= threshold
        selected = values[~include if excluded else include, 1:]
        if len(selected):
            kept.append(ep)
            means.append(selected.mean(axis=0))
            n += len(selected)
    return kept, np.asarray(means), n


def interval_summary(episodes, rows, threshold, excluded=False):
    kept, means, count = select(episodes, rows, threshold, excluded)
    result = {"intervals": count, "episodes": len(kept), "tasks": len({ep.task for ep in kept})}
    for name, values in zip(METRICS, means.T):
        estimate = posthoc.boot(kept, values)
        result[name] = {"value": estimate["value"], "ci": estimate["ci"]}
    return result


def compare_tasks(samples, threshold):
    """Equal task weights. Keep each episode's three measurements together in every draw."""
    common = sorted({ep.task for ep in samples["ood"][0]} & {ep.task for ep in samples["id"][0]})
    rng = np.random.default_rng(stats.SEED)
    metrics = ("imag_sim", "partner_sim", "partner_advantage")
    columns = [METRICS.index(name) for name in metrics]
    result = {"tasks": common}
    draws = {}
    for name, (episodes, rows) in samples.items():
        kept, means, _ = select(episodes, rows, threshold)
        by_task = {}
        task_draws = []
        for task in common:
            indices = [i for i, ep in enumerate(kept) if ep.task == task]
            if not indices:
                raise ValueError(f"No eligible {name} episodes for task {task}")
            group = means[indices][:, columns]
            by_task[str(task)] = {"episodes": len(group), **dict(zip(metrics, group.mean(0).tolist()))}
            resamples = rng.integers(len(group), size=(stats.REPS, len(group)))
            task_draws.append(group[resamples].mean(1))
        draws[name] = np.mean(task_draws, axis=0)
        result[name] = {"by_task": by_task, "episodes": sum(t["episodes"] for t in by_task.values())}
        for i, metric in enumerate(metrics):
            result[name][metric] = {
                "value": float(np.mean([task[metric] for task in by_task.values()])),
                "ci": np.quantile(draws[name][:, i], [.025, .975]).tolist(),
            }
    delta = draws["ood"] - draws["id"]
    result["ood_minus_id"] = {
        metric: {"value": result["ood"][metric]["value"] - result["id"][metric]["value"],
                 "ci": np.quantile(delta[:, i], [.025, .975]).tolist()}
        for i, metric in enumerate(metrics)
    }
    return result


def terminal_coverage(episodes, directory, gates):
    """Count available simulator labels at omitted final steps, without predicting new labels."""
    extra = {}
    omitted_successes = 0
    for ep in episodes:
        if bool(ep.pred[-1].all()) != ep.success:
            raise ValueError(f"Terminal predicates disagree with success for {ep.stem}")
        if ep.it[-1, -1] == ep.T - 1:
            continue
        with np.load(directory / f"{ep.stem}.npz", allow_pickle=True) as data:
            if len(data["fin_real_jpg"]) != 1 or not len(data["fin_imag_t"]):
                raise ValueError(f"Missing terminal material for {ep.stem}")
        omitted_successes += int(ep.success)
        for entry, columns in vlm.units(ep):
            extra.setdefault(entry[0], []).append(bool(ep.pred[-1, columns].all()))
    newly_two_class = []
    for question, labels in sorted(extra.items()):
        real = gates[question]["real"]
        if real["ba"] is None and (real["n_pos"] or any(labels)) and (real["n_neg"] or not all(labels)):
            newly_two_class.append(question)
    return {"successes_with_terminal_step_outside_scored_chunks": omitted_successes,
            "goal_questions_gaining_both_classes_with_final_real_frames": newly_two_class}


def label_audit(episodes, measures, directory):
    gates = goal.vlm_gate(episodes, measures)
    goal_types = {str(q) for m in measures.values() for q in m["q_goal"]}
    factor_gates = {factor: goal.vlm_gate([e for e in episodes if e.factor == factor], measures)
                    for factor in {e.factor for e in episodes if e.ood}}
    coverage = Counter()
    for ep in episodes:
        keep = passing_questions(gates, factor_gates[ep.factor] if ep.ood else gates)
        questions = set(measures[ep.stem]["q_goal"])
        if questions & keep:
            coverage["any"] += 1
        if questions <= keep:
            coverage["complete"] += 1

    by_type = {}
    for kind, questions in (("goal", goal_types), ("holding", set(gates) - goal_types)):
        failures = Counter()
        for question in questions:
            reasons = set()
            for source in ("real", "rt"):
                gate = gates[question][source]
                if gate["ba"] is None:
                    reasons.add("single_class")
                elif gate["ba"] < goal.BA_MIN:
                    reasons.add("low_balanced_accuracy")
                if gate["fpr_gate"] is False:
                    reasons.add("high_false_positive_rate")
            failures.update(reasons)
        by_type[kind] = {"questions": len(questions), "passed": sum(gates[q]["pass"] for q in questions),
                         "failure_counts_overlapping": dict(sorted(failures.items()))}
    return {"episodes": len(episodes), "by_type": by_type, "episodes_with_any_goal_unit": coverage["any"],
            "episodes_with_all_goal_units": coverage["complete"], "successes": sum(e.success for e in episodes),
            **terminal_coverage(episodes, directory, gates),
            "passing_questions": sorted(q for q, gate in gates.items() if gate["pass"]),
            "per_question": {q: {"kind": "goal" if q in goal_types else "holding", **gates[q]}
                             for q in sorted(gates)}}


def main(root, output):
    variants = (HERE.parent / "fastwam_e7_rescue/variants.txt").read_text().split()
    plus = load_sample(root, "ood", {f"libero_plus_t{int(v):02d}_i00_s42" for v in variants})
    ordinary = load_sample(root, "idb", {f"libero_10_t{t:02d}_i{i:02d}_s42" for t in range(10) for i in (7, 8)})
    report = {"model": "lingbot_va", "seed": 42, "units": "px at 128", "bootstrap_seed": stats.SEED,
              "bootstrap_reps": stats.REPS, "partner_all_tasks": ood.ood_minus_id(*plus, *ordinary)}
    audit = {"min_balanced_accuracy": goal.BA_MIN, "max_fpr": goal.FPR_MAX,
             "min_negatives_for_fpr": goal.MIN_NEG}
    samples = {}
    for name, (episodes, measures) in (("ood", plus), ("id", ordinary)):
        rows = interval_errors(episodes, measures)
        samples[name] = episodes, rows
        report[name] = {str(t): interval_summary(episodes, rows, t) for t in (1, 2, 3, 4)}
        report[name]["all"] = interval_summary(episodes, rows, np.inf)
        report[name]["excluded_at_2"] = interval_summary(episodes, rows, posthoc.TAU, excluded=True)
        directory = root / ("ood_eps" if name == "ood" else "idb_eps")
        audit[name] = label_audit(episodes, measures, directory)
    report["common_tasks"] = {"2": compare_tasks(samples, posthoc.TAU), "all": compare_tasks(samples, np.inf)}
    original = json.loads((HERE / "ood_conf.json").read_text())
    for key, reference in (("2", original["c1"]["nearest_minus_imag"]),
                           ("all", original["p1_bounds"]["sim:nearest_any_step_minus_imag"])):
        result = report["ood"][key]["advantage"]
        for field in ("value", "ci"):
            np.testing.assert_allclose(result[field], reference[field], atol=1e-8, rtol=0)
    output.mkdir(parents=True, exist_ok=True)
    for filename, values in [("trajectory_followup.json", report), ("labeler_audit.json", audit)]:
        (output / filename).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Assembled CORR2 results root")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.root, args.output)
