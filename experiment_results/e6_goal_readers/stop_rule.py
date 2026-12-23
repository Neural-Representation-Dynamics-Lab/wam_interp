"""Endpoint-only candidate rules. The rank cutoffs here carry no coverage guarantee."""
from __future__ import annotations

from math import floor


def conservative_calibration(values, labels):
    pos, neg = [], []
    for x, y in zip(values, labels, strict=True):
        (pos if y else neg).append(float(x))
    i = floor(.1*(1+len(pos)))
    j = floor(.02*(1+len(neg)))
    if min(i, j) < 1:
        raise ValueError("Not enough calibration cases")
    low, high = sorted(pos)[i-1], sorted(neg)[-j]
    if low > high:
        raise ValueError("Overlapping decisions")
    return dict(negative_below=low, positive_above=high, positive_rank=i, negative_rank=j,
                successes=len(pos), failures=len(neg))


def answer(value, calibration, selective=True):
    """1 for positive, 0 for negative, -1 for unresolved. Use a four-sample rise."""
    if value > calibration["positive_above"]:
        return 1
    if selective and value >= calibration["negative_below"]:
        return -1
    return 0


def measure(q):
    p, n = q["positive"], q["negative"]
    yp, yn = q["tp"]+q["fn"], q["tn"]+q["fp"]
    ba = .5*(q["tp"]/yp + q["tn"]/yn) if min(yp, yn) else None
    fpr = q["fp"]/yn if yn else None
    observed = bool(yp >= .8*p and yn >= .8*n and fpr is not None and fpr <= .02
                    and ba is not None and ba >= .85)
    return dict(unknown_positive=p-yp, unknown_negative=n-yn, answered_ba=ba, answered_fpr=fpr,
                coverage_positive=yp/p, coverage_negative=yn/n,
                lower_ba=.5*(q["tp"]/p+q["tn"]/n), upper_ba=1-.5*(q["fn"]/p+q["fp"]/n),
                three_targets=observed, negative_shortfall=max(0, 50-yn),
                all_pooled=observed and yn >= 50)


def summarize(values, labels, calibration, selective=True):
    q = dict(positive=0, negative=0, tp=0, tn=0, fp=0, fn=0)
    for x, y in zip(values, labels, strict=True):
        q["positive" if y else "negative"] += 1
        vote = answer(float(x), calibration, selective)
        if vote != -1:
            q[("fn", "tp")[vote] if y else ("tn", "fp")[vote]] += 1
    return {**q, **measure(q)}
