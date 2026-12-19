"""Recompute the RoboRewardBench comparisons from two frozen sets of ratings.

This file is optional for the offline arithmetic checks. It operates on numeric
predictions and the test metadata returned by rewardbench.records.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau

from rewardbench import check, digest, encoded

GRADES = np.arange(1, 6)
INTEGER_RULES = ("sft", "reasoning", "mixture", "sft_median", "reasoning_median")
PRIMARY = INTEGER_RULES[:3]
CONTRASTS = ("reasoning_minus_sft", "mixture_minus_reasoning")


def distribution(rating):
    logits = rating["logits5"]
    score = rating["score"]
    check(score is None or (type(score) is int and 1 <= score <= 5), "Unknown grade")
    if logits is None:
        return (GRADES == (score or 3)).astype(float)
    raw = np.asarray(logits, dtype=float)
    check(raw.shape == (5,) and np.isfinite(raw).all(), "Need five finite digit scores")
    check(score and raw[score-1] == max(raw), "Generated grade is not a mode")
    masses = np.exp(raw - raw.max())
    return masses / masses.sum()


def median(p):
    check(p.ndim == 2 and p.shape[1] == 5 and np.allclose(p.sum(1), 1), "Wrong probability shape")
    check(p.min() >= 0, "Negative mass")
    return (p.cumsum(axis=1) < .5).sum(axis=1) + 1


def prepare(rows, runs):
    scores, continuous, masses, valid, coverage = {}, {}, {}, {}, {}
    expected = {r["id"] for r in rows}
    for key in ("sft", "reasoning"):
        check(set(runs[key]) == expected, "Input list changed")
        ratings = [runs[key][r["id"]] for r in rows]
        scores[key] = np.asarray([q["score"] or 3 for q in ratings], dtype=int)
        valid[key] = np.asarray([q["score"] is not None for q in ratings])
        masses[key] = np.stack([distribution(r) for r in ratings])
        coverage[key] = {
            "valid": int(valid[key].sum()),
            "strict": sum(bool(q["strict"]) for q in ratings),
            "digit_logits": sum(q["logits5"] is not None for q in ratings),
            "fingerprint": digest(encoded([[x["score"], x["logits5"], x["strict"]] for x in ratings])),
        }
        scores[key + "_median"] = median(masses[key])
        valid[key + "_median"] = valid[key]
        continuous[key + "_mean"] = masses[key] @ GRADES
    mix = .5 * (masses["sft"] + masses["reasoning"])
    scores["mixture"] = median(mix)
    # The ensemble has a defined estimate even if a component needs the fixed fallback.
    valid["mixture"] = np.ones(len(rows), dtype=bool)
    continuous["mixture_mean"] = mix @ GRADES
    continuous["average_grades"] = .5 * (scores["sft"] + scores["reasoning"])
    return scores, valid, continuous, coverage


def summarize(y, x, valid):
    """Column zero denotes a missing raw answer. It costs |3-y| in MAE."""
    check(len(y) == len(x) == len(valid) and len(x), "Empty panel")
    table = np.bincount((y-1)*6 + np.where(valid, x, 0), minlength=30).reshape(5, 6)
    distance = abs(y-x)
    high = np.maximum(5-y, y-1)
    good = int(((distance == 0) & valid).sum())
    close = int(((distance <= 1) & valid).sum())
    positives = y == 5
    tp = int((positives & (x == 5) & valid).sum())
    tn = int((~positives & (x < 5) & valid).sum())
    ba = None if positives.all() or not positives.any() else .5 * (tp/positives.sum() + tn/(~positives).sum())
    tau = float(kendalltau(y, x).statistic) if len(set(y)) > 1 and len(set(x)) > 1 else None
    return {
        "n": len(y), "answered": int(valid.sum()), "table": table.tolist(),
        "mae": float(distance.mean()),
        "mae_bounds": [float((valid*distance).mean()), float(np.where(valid, distance, high).mean())],
        "exact": good, "within_one": close, "off_by_two_or_more": int(valid.sum())-close,
        "bias": float((x-y).mean()), "tau_b": tau, "full_ba": None if ba is None else float(ba),
    }


def pairs(rows, y, scores):
    """Separate same pixels with different commands from changes under a fixed command."""
    out = {}
    for field in ("same_video", "same_trial_task"):
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            group = r["video"] if field == "same_video" else (r["group"], r["text"])
            groups[group].append(i)
        high, low = [], []
        count = 0
        for ids in groups.values():
            n = len(high)
            for a in ids:
                for b in ids:
                    if y[a] <= y[b]:
                        continue
                    different = "text" if field == "same_video" else "video"
                    if rows[a][different] == rows[b][different]:
                        continue
                    high.append(a)
                    low.append(b)
            count += len(high) > n
        methods = {}
        for k, x in scores.items():
            d = x[high] - x[low]
            methods[k] = dict(wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                              credit=float(((d > 0) + .5*(d == 0)).mean()) if high else None)
        out[field] = dict(groups=count, comparisons=len(high), methods=methods)
    return out


def intervals(rows, loss, family, draws=10000):
    """Paired resampling. Groups can have unequal row counts."""
    logs = np.column_stack([loss, np.ones(len(rows), dtype=int)])
    by = defaultdict(dict)
    for i, r in enumerate(rows):
        source, unit = (r["source"], r["group"]) if family else ("all", i)
        by[source].setdefault(unit, np.zeros(logs.shape[1], dtype=int))
        by[source][unit] += logs[i]
    rng = np.random.default_rng(18122026)
    total = np.zeros((draws, logs.shape[1]), dtype=np.int64)
    for k in sorted(by):
        block = np.stack(list(by[k].values()))
        for begin in range(0, draws, 96):
            size = min(draws-begin, 96)
            index = rng.integers(len(block), size=(size, len(block)))
            total[begin:begin+size] += block[index].sum(axis=1)
    values = total[:, :-1] / total[:, -1, None]
    fields = np.column_stack([values, np.diff(values, axis=1)])
    return {
        "units": sum(map(len, by.values())), "draws": draws,
        "intervals": {
            k: {"p95": np.quantile(val, [.025, .975]).tolist(),
                "p975": np.quantile(val, [.0125, .9875]).tolist()}
            for k, val in zip(PRIMARY+CONTRASTS, fields.T, strict=True)
        },
    }


def report(rows, runs, draws=10000):
    scores, valid, continuous, coverage = prepare(rows, runs)
    y = np.array([r["reference"] for r in rows])
    source = np.array([r["source"] for r in rows])
    clusters = np.array([r["group"] for r in rows])
    check(len(y) == 2831 and (source == "robo_arena").sum() == 1000, "Wrong test split")
    check(len(set(clusters)) == 1172 and len(set(clusters[source == "robo_arena"])) == 158,
          "Connected component mismatch")
    check(len(set(zip(source, clusters))) == len(set(clusters)), "Source-crossing cluster")

    def panel(mask):
        error = np.column_stack([abs(scores[k][mask] - y[mask]) for k in PRIMARY])
        differences = np.diff(error, axis=1)
        return {
            "n": int(mask.sum()), "families": len(set(clusters[mask])),
            "methods": {k: summarize(y[mask], scores[k][mask], valid[k][mask]) for k in INTEGER_RULES},
            "continuous_mae": {k: float(abs(v[mask]-y[mask]).mean()) for k, v in continuous.items()},
            "paired_errors": {
                name: dict(delta=float(vals.mean()), histogram=np.bincount(4+vals, minlength=9).tolist())
                for name, vals in zip(CONTRASTS, differences.T, strict=True)
            },
        }

    sources = {str(k): panel(source == k) for k in sorted(set(source))}
    macro = {k: float(np.mean([q["methods"][k]["mae"] for q in sources.values()])) for k in INTEGER_RULES}
    split = {}
    for name, mask in (("all", y > 0), ("arena", source == "robo_arena"), ("oxe", source != "robo_arena")):
        data = [r for r, keep in zip(rows, mask, strict=True) if keep]
        loss = np.column_stack([abs(scores[k][mask]-y[mask]) for k in PRIMARY])
        split[name] = panel(mask)
        split[name]["families_boot"] = intervals(data, loss, True, draws)
        split[name]["rows_boot"] = intervals(data, loss, False, draws)
    return dict(panels=split, macro_mae=macro, sources=sources, coverage=coverage,
                related=pairs(rows, y, {k: scores[k] for k in PRIMARY}))
