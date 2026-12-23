"""How much of apparent goal-reading accuracy survives a change of truth?"""

from __future__ import annotations

import numpy as np

from cohorts import require
from decision import calls, confusion, conjunction


def initial_truth(panel, geometry, manifest):
    """The carry-forward baseline alone sees the simulator's opening truth.

    The reader scores must be computed before calling this function. An opening
    simulator answer is never a feature for the learned methods.
    """
    from cohorts import load

    source = load(manifest / "index.json")
    clock = panel.grid[0]
    result = np.empty_like(panel.y[clock])
    for case in panel.ids:
        use = panel.key[clock, 0] == case
        steps = panel.key[clock, 2][use]
        with np.load(geometry / f"{case:05d}.npz", allow_pickle=False) as data:
            require(str(data["check"]) == source[case]["check"], "Changed physical reference")
            times = data["t"]
            prior = np.searchsorted(times, steps - 8)
            current = np.searchsorted(times, steps)
            require(
                np.array_equal(times[prior], steps - 8) and np.array_equal(times[current], steps),
                "Incomplete window",
            )
            require(np.array_equal(data["labels"][current], panel.y[clock][use]), "Window mismatch")
            result[use] = data["labels"][prior]
    require(np.array_equal(result >= 0, panel.y[clock] >= 0), "Different question at opening")
    return result


def pooled(panel, score):
    """A common cutoff with at most 1% false yes on either development source."""
    require(panel.split == "dev", "Calibration is development-only")
    thresholds = []
    for ix in panel.grid[:2]:
        negative = score[ix][panel.y[ix] == 0]
        require(len(negative) >= 100, "Insufficient pooled negatives")
        thresholds.append(float(np.sort(negative)[-1 - len(negative) // 100]))
    return max(thresholds)


def counts(prior, truth, answer):
    active = truth >= 0
    changed = active & (prior != truth)
    still = active & ~changed
    return dict(
        questions=confusion(truth[active], answer[active]),
        changed=confusion(truth[changed], answer[changed]),
        unchanged=confusion(truth[still], answer[still]),
        complete=confusion((truth != 0).all(1), conjunction(answer, active)),
    )


def shifts(panel, values, start, cut):
    clock = panel.grid[0]
    y = panel.y[clock]
    result = {"copy": counts(start, y, start)}
    for name, threshold in (("zero", 0.0), ("pooled", cut)):
        streams = {}
        for key, ix in zip(("real", "reconstruction", "forecast"), panel.grid, strict=True):
            pred = calls(values[ix], (threshold, threshold))
            streams[key] = counts(start, y, pred)
        result[name] = streams
    return result
