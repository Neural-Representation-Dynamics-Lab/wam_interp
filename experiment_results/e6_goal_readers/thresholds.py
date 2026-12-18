"""Threshold feasibility for one score and one binary label.

These routines take ordinary Python sequences, no video or training dependencies.
Cutoffs are never returned. A positive call always corresponds to high scores.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import isfinite

from audit import check, ratio


def counts(negative, positive, tn, fp, fn, tp):
    """Missing answers stay in both denominators for coverage."""
    check(min(tn, fp, fn, tp) >= 0 and tn + fp <= negative and fn + tp <= positive,
          "Impossible counts")
    n = tn + fp
    p = fn + tp
    ba = (tn/n + tp/p)/2 if n and p else None
    return dict(
        negative=negative, positive=positive, tn=tn, fp=fp, fn=fn, tp=tp,
        missing_neg=negative-n, missing_pos=positive-p, coverage_neg=n/negative, coverage_pos=p/positive,
        fpr=ratio(fp, n), recall=ratio(tp, p), precision=ratio(tp, tp+fp), negative_predictive=ratio(tn, tn+fn),
        balanced=ba, min_accuracy=(tn+tp)/(negative+positive), max_accuracy=1-(fn+fp)/(negative+positive),
        meets=(5*n >= 4*negative and 5*p >= 4*positive and 50*fp <= n and
               10*(tn*p+tp*n) >= 17*n*p),
    )


def fixed(labels, calls):
    values = Counter(zip(labels, calls, strict=True))
    check(set(labels) == {0, 1} and set(calls) <= {-1, 0, 1}, "Expected two classes and ternary calls")
    p = sum(labels)
    return counts(len(labels)-p, p, values[0, 0], values[0, 1], values[1, 0], values[1, 1])


def ceiling(neg, pos, tp):
    """Any admissible choice must answer at least ceil(4*pos/5) positives."""
    check(min(neg, pos) > 0 and 0 <= tp <= pos, "Invalid class sizes")
    denominator = (4*pos + 4)//5
    return (1 + min(denominator, tp)/denominator)/2


def envelope(labels, scores):
    """Evaluate all cuts of the observed scores in O(k^2) time and O(k) memory.

    Scores are finite numbers, or None for unavailable answers. The result
    counts distinct partitions of the score blocks. It includes partitions
    that would have an empty positive or negative side.
    """
    check(set(labels) == {0, 1}, "Missing class")
    by_score = {}
    for y, value in zip(labels, scores, strict=True):
        if value is None:
            continue
        check(isfinite(value), "Invalid score")
        by_score.setdefault(value, [0, 0])[y] += 1
    prefix = [(0, 0)]
    for score in sorted(by_score):
        n, p = prefix[-1]
        a, b = by_score[score]
        prefix.append((n+a, p+b))
    observed_n, observed_p = prefix[-1]
    n = sum(z == 0 for z in labels)
    p = len(labels) - n
    # Do not slice a tie between the two decided sides.
    limit = n//50
    top = 0
    info = {name: dict(total=0, eligible=0, met=0, best=None) for name in ("single", "selective")}
    best = {key: Fraction(-1) for key in info}
    for hi, (before_n, before_p) in enumerate(prefix):
        fp = observed_n-before_n
        tp = observed_p-before_p
        info["selective"]["total"] += hi+1
        info["single"]["total"] += 1
        if fp > limit:
            continue
        top = max(top, tp)
        for lo in range(hi, -1, -1):
            tn, fn = prefix[lo]
            nn = fp+tn
            pp = tp+fn
            if 50*fp > nn or 5*nn < 4*n or 5*pp < 4*p:
                # Both coverage fractions and the answered negative count
                # are non-increasing as the lower edge moves left.
                break
            numerator = tn*pp + tp*nn
            denominator = 2*nn*pp
            for name in (("selective", "single") if lo == hi else ("selective",)):
                rec = info[name]
                rec["eligible"] += 1
                rec["met"] += int(10*numerator >= 17*nn*pp)
                if numerator*best[name].denominator > best[name].numerator*denominator:
                    best[name] = Fraction(numerator, denominator)
                    rec["best"] = counts(n, p, tn, fp, fn, tp)
    return dict(negative=n, positive=p, evaluated_negative=observed_n, evaluated_positive=observed_p,
                blocks=len(by_score), fp_budget=limit, max_detections=top, bound=ceiling(n, p, top), **info)


def compare(labels, models):
    """For each model give one (emitted grade, expected grade) pair per item."""
    check(len(models) == 3, "Need three readers")
    calls = {}
    continuous = {}
    fallback = {}
    for tag, rows in models.items():
        check(len(rows) == len(labels), "Incomplete panel")
        values = []
        high = []
        resolved = 0
        for grade, score in rows:
            if grade is None:
                check(score is None, "Expected value for missing answer")
                high.append(-1)
                values.append(None)
                continue
            check(grade in (1, 2, 3, 4, 5), "Invalid emitted rating")
            high.append(int(grade == 5))
            resolved += int(score is None)
            score = grade if score is None else score
            check(1-1e-10 <= score <= 5+1e-10, "Invalid expected grade")
            values.append(score)
        fallback[tag] = resolved
        calls[tag+"_grade"] = high
        continuous[tag] = values
    majority, unanimous = [], []
    for row in zip(*calls.values(), strict=True):
        majority.append(1 if row.count(1) >= 2 else 0 if row.count(0) >= 2 else -1)
        unanimous.append(row[0] if len(set(row)) == 1 else -1)
    calls["majority"] = majority
    calls["unanimous"] = unanimous
    continuous["equal"] = [None if None in v else sum(v)/3 for v in zip(*continuous.values(), strict=True)]
    for tag, scores in continuous.items():
        calls[tag] = [-1 if s is None else int(s >= 4.5) for s in scores]
    return {
        "fallback": fallback,
        "rules": {k: fixed(labels, v) for k, v in calls.items()},
        "thresholds": {k: envelope(labels, v) for k, v in continuous.items()},
    }
