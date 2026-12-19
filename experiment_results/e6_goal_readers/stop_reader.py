"""Four-command diagnostics on camera recordings. No simulator label goes into a score."""
from __future__ import annotations

import numpy as np

TASKS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 10),
         (11, 12), (0, 2), (13, 14), (15, 16))


def pixels(previous, current):
    """Mean absolute change in unsigned RGB intensities. No task or neural network."""
    if previous.dtype != np.uint8 or current.dtype != np.uint8 or current.shape != previous.shape:
        raise ValueError("Expected matching RGB images in uint8")
    # Cast before subtracting. The signed differences are in [-255, 255].
    return np.abs(current.astype(np.int16) - previous).mean(axis=(-3, -2, -1))


def scores(previous, current, earlier_logits, last_logits, offsets, tasks, fits):
    """All the methods share a pair of equally spaced front views."""
    i = np.asarray(TASKS)[np.asarray(tasks)]
    a, b = (np.clip(np.asarray(z, dtype=float), -10, 10) - offsets
            for z in (earlier_logits, last_logits))
    level = np.take_along_axis(b, i, axis=1).min(axis=1)
    rise = level - np.take_along_axis(a, i, axis=1).min(axis=1)
    result = dict(pixels=pixels(previous, current), any_head=np.abs(b-a).mean(axis=1),
                  level=level, rise=rise, zero=level.copy())
    for key, m in fits.items():
        z = (np.column_stack((level, rise)) - m["center"]) / m["scale"]
        result[key] = (z * m["coefficients"]).sum(axis=1) + m["intercept"]
    return result


def calibrate(level, rise, success, *, timing):
    """Use only earlier episodes. Inputs include at least the final two calls per episode."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(success, bool)
    a = np.stack([level, rise], axis=2)
    x, target = a[:, -1], y
    weights = np.where(y, 0.5/y.sum(), (0.25 if timing else 0.5)/(~y).sum())
    if timing:
        x = np.vstack([x, a[y, -2]])
        target = np.r_[y, np.zeros(y.sum(), bool)]
        weights = np.r_[weights, np.full(y.sum(), 0.25/y.sum())]
    center = np.average(x, weights=weights, axis=0)
    scale = np.sqrt(np.average((x-center)**2, weights=weights, axis=0))
    model = LogisticRegression(solver="lbfgs", C=1, tol=1e-10, max_iter=250)
    model.fit((x-center)/scale, target, sample_weight=weights * len(y))
    if model.n_iter_[0] >= model.max_iter:
        raise ValueError("Incomplete fit")
    return dict(center=center.tolist(), scale=scale.tolist(), intercept=float(model.intercept_[0]),
                coefficients=model.coef_[0].tolist())


def within_sides(truth, score):
    """Equal weight to each variant with both a success and a failure."""
    from collections import defaultdict

    by_side = defaultdict(lambda: ([], []))
    for item, value in zip(truth, score, strict=True):
        by_side[item["pair"], item["side"]][item["label"]].append(value)
    credit, order = [], np.zeros(3, dtype=np.int64)
    for neg, pos in by_side.values():
        if neg and pos:
            d = np.sign(np.subtract.outer(pos, neg))
            credit.append(float((1+d).mean()/2))
            order += np.bincount(d.astype(int).ravel()+1, minlength=3)
    return dict(variants=len(credit), comparisons=int(order.sum()), wins=int(order[2]),
                ties=int(order[1]), losses=int(order[0]), share=sum(credit)/len(credit))


def replay(archive):
    from audit import check, read
    from world_data import records

    observations, truth = records(archive)
    report = read("stopping")
    s = pixels(observations[:, 2], observations[:, 3])
    p = s > report["choice"]["cuts"]["pixels"]
    y = np.asarray([r["label"] for r in truth], dtype=bool)
    t = report["external"]["methods"]["pixels"]
    check(t["tp"] == int(p[y].sum()) and t["fp"] == int(p[~y].sum()), "Unexpected pixel calls")
    a = within_sides(truth, s)
    for k, value in a.items():
        check(abs(value-t["rank"][k]) < 1e-12, "Unexpected within-variant result")
    print("Successes detected", t["tp"], "/", int(y.sum()), "False alarms", t["fp"], "/", int((~y).sum()))
    print("Within-variant ordering", a)


if __name__ == "__main__":
    import argparse
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("archive")
    replay(args.parse_args().archive)
