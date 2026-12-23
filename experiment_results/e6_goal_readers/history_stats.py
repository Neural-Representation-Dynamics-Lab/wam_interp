"""Derive paired history comparisons from counts without reading videos or private predictions."""
from __future__ import annotations

from itertools import product

PLAN = "f88d0afbe39d373a84d93b22a311b5b63268af35af118bddd354196a4f20d9b3"
SEED = 19122026
SPANS = ("rolling", "late", "broad")
RULES = ("native", "expected", "direct")
KEYS = tuple(m + "_" + h for m, h in product(RULES, SPANS))
PAIRS = {
    "alignment": ("native_broad", "native_late"),
    "direct": ("direct_broad", "direct_late"),
    "format": ("direct_broad", "native_broad"),
    "expected": ("expected_broad", "expected_late"),
}
# The first six counts suffice for both primary contrasts.
FIELDS = ("n", "success", "exact", "tp", "tn", "premature", "timeout_any", "two_no")
STATS = ("exact", "balanced")


def flatten(g):
    return [v for name in ("successful", "timeout") for row in g[name] for v in row]


def counts(grid):
    yes, no = grid["successful"], grid["timeout"]
    # Both axes are unknown, negative, positive, with the earlier call in the rows.
    hits = sum(map(sum, yes))
    n = hits + sum(map(sum, no))
    final = sum(r[2] for r in yes)
    tn = sum(r[1] for r in no)
    alarm = sum(no[2]) + no[0][2] + no[1][2]
    return [n, hits, yes[1][2], final, tn, sum(yes[2]), alarm, no[1][1]]


def calculation(total):
    n, yes, exact, tp, tn, _, _, _ = total
    return {"exact": exact/yes, "balanced": .5*(tp/yes + tn/(n-yes))}


def difference(values):
    effects = {label: values[a]-values[b] for label, (a, b) in PAIRS.items()}
    effects["interaction"] = effects["direct"] - effects["alignment"]
    return effects


def resample(blocks):
    """Paired differences over starts within each task, then across whole tasks."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, 6, (10000, 10, 6))
    first = (draw[..., None] == np.arange(6)).sum(2).reshape(10000, 60)
    second = np.repeat(rng.multinomial(10, [.1]*10, size=10000), 6, axis=1)
    omit = np.repeat(1-np.eye(10, dtype=int), 6, axis=1)
    groups = {"starts": first, "tasks": second, "omit": omit, "pooled": np.ones((1, 60))}
    result = {}
    for unit, w in groups.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = {k: calculation((w @ np.asarray(rows)).T) for k, rows in blocks.items()}
        for key in STATS:
            diff = difference({k: r[key] for k, r in vals.items()})
            for name, values in diff.items():
                item = result.setdefault(name, {}).setdefault(key, {})
                if unit == "pooled":
                    item["point"] = float(values[0])
                elif unit == "omit":
                    item["omit_task"] = [float(x) if np.isfinite(x) else None for x in values]
                else:
                    v = values[np.isfinite(values)]
                    limits = {"valid": len(v)}
                    for prob, label in ((.025, "ci95"), (.0125, "ci975")):
                        if label == "ci975" and name != "alignment":
                            continue
                        limits[label] = np.quantile(v, [prob, 1-prob]).tolist() if len(v) >= 9500 else None
                    item[unit] = limits
    return result
