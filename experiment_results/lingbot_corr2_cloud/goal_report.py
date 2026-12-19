"""Recheck every held-out label against simulator predicates, then report eligibility by suite and factor."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import terminal
import validate_goals as v
from corr2 import goal, stats, vlm


def index(rows):
    by_key = {}
    for row in rows:
        key = row["stem"], row["step"], row["source"], row["question"]
        if key in by_key or not np.isfinite(row["margin"]):
            raise ValueError(f"Invalid prediction {key}")
        by_key[key] = row
    return by_key


def controls(rows):
    by_question = defaultdict(list)
    for row in rows:
        if row["paired"]:
            by_question[row["question"]].append(row)
    return {q: {s: v.metric([r for r in values if r["source"] == s]) for s in v.SOURCES}
            for q, values in sorted(by_question.items())}


def qualified(results, strict=True):
    # The original gate flags <50 negatives but allows BA-only passes.
    def ok(m):
        if strict:
            return m["validated"]
        return (m["ba"] is not None and m["ba"] >= goal.BA_MIN
                and (not m["sufficient_negatives"] or m["fpr"] <= goal.FPR_MAX))
    return {q for q, sources in results.items() if all(ok(sources[s]) for s in v.SOURCES)}


def summary(rows, factors):
    tests = controls(rows)
    eligible = qualified(tests)
    grouped = {f: controls([r for r in rows if factors[r["stem"]] == f])
               for f in sorted(set(factors.values()))}
    stop = defaultdict(list)
    for r in rows:
        if r["source"] == "real" and r["stop"]:
            stop[r["stem"]].append(r)
    if set(stop) != set(factors):
        raise ValueError("Missing executed endpoint")
    full = [{"truth": all(x["truth"] for x in rs), "margin": min(x["margin"] for x in rs)} for rs in stop.values()]
    covered = [stem for stem, rs in stop.items()
               if {r["question"] for r in rs} <= eligible & qualified(grouped[factors[stem]])]
    metrics = {}
    for src in v.SOURCES:
        paired = [r for r in rows if r["source"] == src and r["paired"]]
        metrics[src] = v.metric(paired)
        # Jointly resample all answers and times within an episode.
        counts = []
        for stem in sorted(stop):
            m = v.metric([r for r in paired if r["stem"] == stem])
            counts.append([m[k] for k in ("tp", "fn", "tn", "fp")])
        rng = np.random.default_rng(stats.SEED)
        tp, fn, tn, fp = np.array(counts)[rng.integers(len(stop), size=(stats.REPS, len(stop)))].sum(1).T
        keep = (tp + fn > 0) & (tn + fp > 0)
        ba = .5 * (tp[keep] / (tp + fn)[keep] + tn[keep] / (tn + fp)[keep])
        metrics[src]["ba_episode_ci95"] = np.quantile(ba, [.025, .975]).tolist() if len(ba) else None
        metrics[src]["valid_draws"] = len(ba)
    return {"episodes": len(stop), "matched_controls": metrics, "terminal_full_goal": v.metric(full),
            "terminal_with_matching_rt": sum(rs[0]["paired"] for rs in stop.values()),
            "by_question": tests, "original_gate_pass": sorted(qualified(tests, False)),
            "strict_pass": sorted(eligible), "strict_pass_by_factor": {f: sorted(qualified(t) & eligible)
                                                                       for f, t in grouped.items()},
            "complete_goal_coverage": len(covered)}


def report(root, directory, terminal_path):
    selection = v.select(directory)
    if selection != json.loads((directory / "decision.json").read_text()):
        raise ValueError("Selection changed after development")
    path = directory / f"test-{selection['winner']}.json"
    scored = index(json.loads(path.read_text()))
    baseline = json.loads(terminal_path.read_text())
    if (baseline["model"], baseline["revision"]) != v.MODELS["q25"]:
        raise ValueError("Unexpected baseline")
    result = {"models": v.MODELS, "selection": selection, "test_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "terminal_baseline_sha256": hashlib.sha256(terminal_path.read_bytes()).hexdigest(),
              "independent_human_validation": "pending", "release_forecast_labels": False}
    for name, (eps, measures) in terminal.samples(root):
        factors, old, new = {}, [], []
        for ep in eps:
            if v.split(eps)[ep.stem] == "dev":
                if ep.stem not in selection["dev_episodes"]:
                    raise ValueError("Development split mismatch")
                continue
            if ep.stem in selection["dev_episodes"]:
                raise ValueError("Episode leakage")
            factors[ep.stem] = ep.factor or "id"
            ms = measures[ep.stem]
            truth = goal.actual(ep, ms)
            real, _, partial = terminal.endpoint(ep, root / f"{name}_eps")
            original = baseline["episodes"][ep.stem]
            if hashlib.sha256(real).hexdigest() != original["sha256"]:
                raise ValueError("Terminal image changed")
            for u, (entry, cols) in enumerate(vlm.units(ep)):
                q = entry[0]
                points = [(s, int(step), bool(truth[i, u]), float(ms["g_" + s][i, u]), True)
                          for i, step in enumerate(ms["goal_t"]) for s in v.SOURCES]
                if partial:
                    points.append(("real", ep.T - 1, bool(ep.pred[-1, cols].all()), original["scores"][q], False))
                for src, step, y, margin, paired in points:
                    r = scored.pop((ep.stem, step, src, q))
                    if (r["truth"], r["stop"], r["paired"], r["group"], r["task"]) != (
                            y, step == ep.T - 1, paired, name, ep.task):
                        raise ValueError("Prediction and simulation mismatch")
                    old.append(dict(r, margin=margin))
                    new.append(r)
        result[name] = {"frozen_q25": summary(old, factors), "selected": summary(new, factors)}
    if scored:
        raise ValueError("Unexpected predictions")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "scores", "baseline", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    terminal.write_json(args.output, report(args.root, args.scores, args.baseline))
