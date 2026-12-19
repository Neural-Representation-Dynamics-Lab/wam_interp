"""A five-category prediction rule and numerical checks for the public aggregates.

No model calls, benchmark labels, downloaded weights or fitted calibration are
required to recompute the pooled Pearson correlations from the released sums.
"""
from __future__ import annotations

from math import exp, floor, fsum, isfinite, sqrt
from typing import Iterable, Sequence


def expectation(logits: Sequence[float]) -> float:
    """Return E[score | generated prefix, next token is one of 1, ..., 5]."""
    if len(logits) != 5 or any(not isfinite(x) for x in logits):
        raise ValueError("Expected five finite digit logits in ascending digit order.")
    top = max(logits)
    weights = [exp(x - top) for x in logits]
    return fsum(j * w for j, w in enumerate(weights, 1)) / fsum(weights)


def moments(rows: Iterable[Sequence[float]]) -> list[float]:
    """Reduce (target, hard, expectation) rows to the released sufficient sums."""
    def terms(y, h, e):
        return (1, y, y*y, h, h*h, y*h, e, e*e, y*e, abs(y-h), abs(y-e))

    return merge(terms(*row) for row in rows)


def merge(groups: Iterable[Sequence[float]]) -> list[float]:
    """Pool sources or PA and IA. A pooled correlation differs from a mean."""
    values = list(groups)
    if not values or any(len(row) != 11 for row in values):
        raise ValueError("Missing source or malformed moments.")
    return [fsum(items) for items in zip(*values)]


def evaluate(sums: Sequence[float]) -> dict:
    """Recompute the unrounded source, pooled, or leave-one-source-out scores."""
    n, y, yy, h, hh, yh, e, ee, ye, ah, ae = sums
    if n <= 0 or n != floor(n) or not all(map(isfinite, sums)):
        raise ValueError("Expected finite sums from a nonempty set of clips.")

    def metrics(total, square, product, absolute):
        vy = n * yy - y * y
        vx = n * square - total * total
        if vy <= 0 or vx <= 0:
            raise ValueError("Correlation requires variation in both measurements.")
        return {
            "pearson": (n * product - y * total) / sqrt(vy * vx),
            "mae": absolute / n,
            "mse": (yy + square - 2 * product) / n,
        }

    greedy = metrics(h, hh, yh, ah)
    soft = metrics(e, ee, ye, ae)
    return {
        "n": int(n),
        "greedy": greedy,
        "expectation": soft,
        "difference": soft["pearson"] - greedy["pearson"],
    }
