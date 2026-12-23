"""Counts and verification rules for an automatic goal reader.

These operations use condition decisions, never pixels or file paths. A stream
compares one observation type against the same physical simulator outcomes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import Counter
from typing import Iterable, Sequence


def _count(n):
    if type(n) is not int or n < 0:
        raise ValueError(f"Expected a non-negative integer count, got {n!r}")


def _answers(values: Iterable[int]):
    values = tuple(values)
    if not values or any(type(v) is not int or v not in (-1, 0, 1) for v in values):
        raise ValueError("Supply at least one decision, encoded as -1, 0 or 1")
    return values


def conjunction(values: Iterable[int]) -> int:
    """Combine multiple requirements into one decision. -1 means unresolved."""
    values = _answers(values)
    if 0 in values:
        return 0
    return -1 if -1 in values else 1


def majority(votes: Iterable[int]) -> int:
    """Strict majority of all systems, including those that abstain."""
    votes = _answers(votes)
    for value in (0, 1):
        if 2 * votes.count(value) > len(votes):
            return value
    return -1


def _ratio(a, b):
    return a / b if b else None


@dataclass(frozen=True)
class Counts:
    """Answered negatives, answered positives and unresolved by true class."""

    tn: int
    fp: int
    fn: int
    tp: int
    unknown_neg: int = 0
    unknown_pos: int = 0

    def __post_init__(self):
        for n in asdict(self).values():
            _count(n)

    @classmethod
    def from_pairs(cls, rows: Iterable[tuple[int, int]]) -> Counts:
        """Each pair is (true condition, answer). A negative answer is 0."""
        c = Counter()
        for truth, predicted in rows:
            _answers([truth, predicted])
            if truth < 0:
                raise ValueError("Simulator truth must be binary")
            c[truth, predicted] += 1
        return cls(*(c[k] for k in [(0, 0), (0, 1), (1, 0), (1, 1), (0, -1), (1, -1)]))

    @property
    def neg(self):
        return self.tn + self.fp + self.unknown_neg

    @property
    def pos(self):
        return self.tp + self.fn + self.unknown_pos

    @property
    def n(self):
        return self.neg + self.pos

    def report(self):
        """With unknowns, return answered rates and whole-sample best/worst limits."""
        neg = self.tn + self.fp
        pos = self.tp + self.fn
        right = self.tn + self.tp
        errors = self.fp + self.fn
        bal = (self.tn / neg + self.tp / pos) / 2 if neg and pos else None
        lo = [.5 * (self.tn / self.neg + self.tp / self.pos),
              1 - .5 * (self.fp / self.neg + self.fn / self.pos)] if self.neg and self.pos else [None, None]
        return dict(
            **asdict(self), n=self.n, neg=self.neg, pos=self.pos, answered=pos + neg,
            correct=right, errors=errors, accuracy_answered=_ratio(right, neg + pos),
            coverage=_ratio(neg + pos, self.n),
            coverage_neg=_ratio(neg, self.neg), coverage_pos=_ratio(pos, self.pos),
            fpr=_ratio(self.fp, neg), recall=_ratio(self.tp, pos),
            precision=_ratio(self.tp, self.tp + self.fp), balanced=bal, bounds_ba=lo,
            accuracy_limits=[_ratio(right, self.n), _ratio(self.n - errors, self.n)],
        )


def qualify(counts: Counts, starts_neg: int, starts_pos: int, selective: bool = False):
    """Eligibility and performance for one stream, using exact boundary comparisons.

    starts_neg and starts_pos count distinct physical starts with an answered
    example in that true class. The same physical start may occur on both sides.
    """
    n = counts.tn + counts.fp
    p = counts.tp + counts.fn
    for a, b in [(starts_neg, n), (starts_pos, p)]:
        _count(a)
        if a > b or bool(a) != bool(b):
            raise ValueError("Inconsistent start and outcome counts")
    original = n >= 50 and p > 0
    supported = original and min(starts_neg, starts_pos) >= 2
    if selective:
        covered = n > 0 and p > 0 and 5 * n >= 4 * counts.neg and 5 * p >= 4 * counts.pos
    else:
        covered = n + p == counts.n
    # FPR <= .02, mean of sensitivity and specificity >= .85.
    accurate = 50 * counts.fp <= n and 10 * (counts.tn * p + counts.tp * n) >= 17 * n * p
    return {
        "original_support": original, "support": supported, "coverage": covered,
        "original_pass": original and covered and accurate, "pass": supported and covered and accurate,
    }


def two_streams(real, round_trip, selective=False):
    """Require both controls to pass. One stream is (Counts, neg_starts, pos_starts)."""
    if (real[0].neg, real[0].pos) != (round_trip[0].neg, round_trip[0].pos):
        raise ValueError("Unmatched truth totals between observation streams")
    a = qualify(*real, selective=selective)
    b = qualify(*round_trip, selective=selective)
    return {k: a[k] and b[k] for k in a}


def complete_pairs(matrix: Sequence[Sequence[int]]):
    """Rows are before and columns after. Order is unknown, no, yes on both axes."""
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("Expected a 3 by 3 matrix")
    for row in matrix:
        for n in row:
            _count(n)
    total = sum(map(sum, matrix))
    answered = sum(sum(row[1:]) for row in matrix[1:])
    return dict(
        eligible=total, correct_both=matrix[1][2], reversed=matrix[2][1],
        both_no=matrix[1][1], both_yes=matrix[2][2], abstained=total - answered,
    )


def from_screen(pairs, fp, fn, unknown_negative, unknown_positive, both):
    """Check a paired transition summary, including the limits from its marginals."""
    for n in (pairs, fp, fn, unknown_negative, unknown_positive, both):
        _count(n)
    tn = pairs - fp - unknown_negative
    tp = pairs - fn - unknown_positive
    counts = Counts(tn, fp, fn, tp, unknown_negative, unknown_positive)
    if not max(0, tn + tp - pairs) <= both <= min(tn, tp):
        raise ValueError("Both-correct count outside its possible range")
    return counts


def screen_checks(candidate, baseline):
    """Fixed screen using 100 spatial pairs. Both streams must satisfy all four checks."""
    if candidate["pairs"] != 100 or baseline["pairs"] != 100:
        raise ValueError("The screen requires all 100 spatial pairs")
    return {
        "pair_gain": candidate["both"] >= baseline["both"] + 5,
        "alarms": candidate["fp"] <= baseline["fp"],
        "coverage_positive": candidate["unknown_positive"] <= 20,
        "coverage_negative": candidate["unknown_negative"] <= 20,
    }
