"""Compare all four frozen video formats without choosing a winner or tuning on labels.

Axis order for matrices is model, then (frame count, square size). A score of
zero is a parser failure. It only receives the value three for absolute error.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from rewardbench import check

ARMS = ("8x256", "8x512", "33x256", "33x512")
NETS = ("rr", "r1")
SEED = 19122026
DRAWS = 10000


def effects(x):
    """Retain every model's levels, simple effects and interaction."""
    small, larger, longer, full = (x[..., i] for i in range(4))
    return {
        **{name: x[..., i] for i, name in enumerate(ARMS)},
        "pixels_8": larger-small, "pixels_33": full-longer,
        "frames_256": longer-small, "frames_512": full-larger,
        "interaction": full-larger-longer+small,
    }


def intervals(x, draws):
    check(x.shape == (2, 4) and draws.shape[1:] == x.shape, "Expected a matched factorial")
    result = {}
    for k, f in [("rr", lambda a: a[..., 0, :]), ("r1", lambda a: a[..., 1, :]),
                 ("gap", lambda a: a[..., 1, :]-a[..., 0, :])]:
        z = effects(f(draws))
        block = {}
        for tag, value in effects(f(x)).items():
            finite = z[tag][np.isfinite(z[tag])]
            ci = None if len(finite) < .95 * len(draws) else np.quantile(finite, [.025, .975]).tolist()
            block[tag] = dict(point=float(value), valid=len(finite), ci95=ci)
        result[k] = block
    return result


def grade_report(rows, predictions):
    """predictions[model][setting][hash] is an integer grade or zero."""
    truth = np.array([v["reference"] for v in rows])
    codes = np.array([v["source"] for v in rows])
    grades = np.asarray([[[predictions[m][s][v["id"]] for s in ARMS] for m in NETS] for v in rows])
    check(grades.shape == (2831, 2, 4) and grades.dtype.kind in "iu", "Wrong grading panel")
    check(grades.min() >= 0 and grades.max() <= 5, "Invalid grade")
    errors = abs(np.where(grades == 0, 3, grades) - truth[:, None, None])

    def split(ix):
        a = grades[ix]
        y = truth[ix, None, None]
        return dict(n=int(ix.sum()), total=errors[ix].sum(0).tolist(), exact=(a == y).sum(0).tolist(),
                    missing=(a == 0).sum(0).tolist(), mean=errors[ix].mean(0).tolist(),
                    signed=np.where(a == 0, 0, a-y).sum(0).tolist())

    groups = defaultdict(dict)
    for i, row in enumerate(rows):
        selected = groups[row["source"]]
        local = selected.setdefault(row["group"], np.zeros(9, dtype=np.int64))
        local[:8] += errors[i].ravel()
        local[8] += 1
    check(sum(map(len, groups.values())) == 1172 and len(groups) == 23, "Dependence units changed")
    rng = np.random.default_rng(SEED)
    draws = np.zeros((DRAWS, 9), dtype=np.int64)
    equal = []
    for src in sorted(groups):
        values = np.stack(list(groups[src].values()))
        equal.append(values[:, :-1] / values[:, [-1]])
        for start in range(0, DRAWS, 100):
            sample = rng.integers(len(values), size=(100, len(values)))
            draws[start:start+100] += values[sample].sum(axis=1)
    means = (draws[:, :8]/draws[:, [8]]).reshape(-1, 2, 4)
    report = {src: split(codes == src) for src in sorted(groups)}
    return dict(all=split(truth > 0), sources=report, oxe=split(codes != "robo_arena"),
                equal_family=np.concatenate(equal).mean(0).reshape(2, 4).tolist(),
                equal_source=np.mean([s["mean"] for s in report.values()], axis=0).tolist(),
                paired=intervals(errors.mean(0), means))


def timing_report(truth, start, grades):
    """start is an integer in 0..59. Each consecutive six belong to one task."""
    check(grades.shape == (600, 2, 4, 2) and grades.dtype.kind in "iu", "Timing panel")
    check(grades.min() >= 0 and grades.max() <= 5, "Invalid grade")
    check(len(truth) == 600 and set(truth) == {0, 1} and truth.sum() == 506, "Wrong labels")
    check(np.array_equal(np.bincount(start), np.full(60, 10)), "Pairing changed")
    before, end = grades[..., 0], grades[..., 1]
    y = truth[:, None, None] == 1
    yes, no = end == 5, (end > 0) & (end < 5)
    mat = np.stack([np.broadcast_to(y, end.shape), np.broadcast_to(~y, end.shape),
                    y & yes & (before > 0) & (before < 5), y & yes, ~y & no,
                    before == 5, (before == 0) | (end == 0)], axis=-1)
    unit = np.zeros((60, 2, 4, 7), dtype=np.int64)
    np.add.at(unit, start, mat)
    point = unit.sum(0)

    def metrics(a):
        with np.errstate(invalid="ignore", divide="ignore"):
            return dict(exact=a[..., 2]/a[..., 0],
                        balanced=.5*(a[..., 3]/a[..., 0]+a[..., 4]/a[..., 1]))

    rng = np.random.default_rng(SEED)
    w = rng.multinomial(6, np.full(6, 1/6), size=(DRAWS, 10)).reshape(DRAWS, 60)
    tasks = np.repeat(rng.multinomial(10, np.full(10, .1), size=DRAWS), 6, axis=1)
    result = dict(fields=["success", "timeout", "exact", "tp", "tn", "premature", "missing_pair"],
                  counts=point.tolist())
    for key, weights in (("starts", w), ("tasks", tasks)):
        table = (weights @ unit.reshape(60, -1)).reshape(-1, 2, 4, 7)
        sims = metrics(table)
        result[key] = {k: intervals(value, sims[k]) for k, value in metrics(point).items()}
    return result
