"""Compare near success with a different failed attempt on the same physical start."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite


def indices(outcomes, starts, policies, appearances):
    """Return (success, timeout) indices under two matchings and all successes alone."""
    rows = list(zip(outcomes, starts, policies, appearances, strict=True))
    if len(set(r[1:] for r in rows)) != len(rows):
        raise ValueError("Repeated assignment")
    result = {k: [] for k in ("same_view", "same_policy", "all_successes")}
    failed = defaultdict(list)
    for j, (y, start, model, view) in enumerate(rows):
        if y not in (0, 1):
            raise ValueError("Invalid outcome")
        if not y:
            failed[start].append((j, model, view))
    for i, (y, start, model, view) in enumerate(rows):
        if not y:
            continue
        result["all_successes"].append((i, None))
        for j, model2, view2 in failed[start]:
            if view == view2:
                result["same_view"].append((i, j))
            if model == model2:
                result["same_policy"].append((i, j))
    return result


def order(a, b):
    if a is None or b is None:
        return "missing"
    if not (isfinite(a) and isfinite(b)):
        raise ValueError("Use None for missing scores")
    return "win" if a > b else "loss" if a < b else "tie"


def comparisons(scores, pairs):
    """Each row of scores is (previous, final). Each entry of pairs starts with a success."""
    for i, j in pairs:
        b, a = scores[i]
        values = {"AB": order(a, b)}
        if j is not None:
            c = scores[j][1]
            values["AC"] = order(a, c)
            values["BC"] = order(b, c)
        yield values


def credit(n, wins, ties, missing):
    if n <= 0 or min(wins, ties, missing) < 0 or wins + ties + missing > n:
        raise ValueError("Invalid credit counts")
    lower = (wins + ties/2)/n
    upper = lower + missing/n
    return {"score": .5*(lower+upper), "bounds": [lower, upper]}
