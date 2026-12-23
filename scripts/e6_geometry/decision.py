"""Decision and calibration rules. These functions never inspect the evaluation labels."""

from __future__ import annotations

import numpy as np

from cohorts import require


def calls(scores, bounds):
    """Return -1 (defer), 0 (no), 1 (yes). With identical bounds the rule is binary."""
    x = np.asarray(scores)
    require(np.isfinite(x).all(), "Invalid reader output")
    if bounds is None:
        return np.full(x.shape, -1, dtype=np.int8)
    low, high = bounds
    require(np.isfinite([low, high]).all() and low <= high, "Inverted or invalid cutoff")
    return np.where(x <= low, 0, np.where(x > high, 1, -1)).astype(np.int8)


def level(scores, active):
    require(scores.shape == active.shape and active.any(1).all(), "Missing requirement")
    return np.where(active, scores, np.inf).min(1)


def conjunction(decisions, active):
    """Defer a whole scene if any of its required judgments was deferred."""
    require(decisions.shape == active.shape and active.any(1).all(), "Missing requirement")
    return np.where(active, decisions, 1).min(1)


def question_calls(scores, heads, bounds):
    require(heads.shape == scores.shape, "Question ID mismatch")
    result = np.full(scores.shape, -1, np.int8)
    for question in np.unique(heads):
        use = heads == question
        result[use] = calls(scores[use], bounds[str(question)])
    return result


def confusion(truth, answer):
    """Rows are no and yes. Columns are defer, no and yes."""
    require(
        truth.shape == answer.shape and np.isin(truth, (0, 1)).all() and np.isin(answer, (-1, 0, 1)).all(),
        "Binary truth or call out of range",
    )
    codes = truth.astype(int).ravel() * 3 + answer.astype(int).ravel() + 1
    return np.bincount(codes, minlength=6).reshape(2, 3).tolist()


def assess(matrix):
    """Apply the coverage, support, balanced accuracy and false-alarm diagnostics."""
    (dn, tn, fp), (dp, fn, tp) = matrix
    n, p = tn + fp, fn + tp
    cn = n / (dn + n) if dn + n else None
    cp = p / (dp + p) if dp + p else None
    fpr = fp / n if n else None
    ba = (tn / n + tp / p) / 2 if p and n else None
    if n < 50 or p == 0:
        screen = "insufficient"
    elif 5 * n < 4 * (dn + n) or 5 * p < 4 * (dp + p) or 50 * fp > n or 10 * (tn * p + tp * n) < 17 * n * p:
        screen = "fail"
    else:
        screen = "pass"
    return dict(negative_coverage=cn, positive_coverage=cp, fpr=fpr, ba=ba, screen=screen)


def selective(positive, negative, center):
    """Cap false yes at 2% and false no at 5% of all development examples of that class.

    A strict positive comparison handles tied negatives. The no cutoff is just below
    the first forbidden positive. Coverage and errors among answered examples must
    still be measured separately.
    """
    if not len(positive) or not len(negative):
        return None
    high = np.sort(negative)[-1 - len(negative) // 50]
    low = np.nextafter(float(np.sort(positive)[len(positive) // 20]), -np.inf)
    return [min(float(center), float(low)), max(float(center), float(high))]


def threshold(positive, before, timeout, earlier):
    """Development objective. Neither scores nor outcomes from the test folds enter here."""
    require(
        len(positive) == len(before) > 0
        and len(timeout) > 0
        and len(earlier) == len(timeout) + len(positive),
        "Calibration needs both outcomes",
    )
    values = np.concatenate([positive, before, timeout, earlier, [0.0]])
    require(np.isfinite(values).all(), "Invalid calibration scores")
    low = np.nextafter(values.min(), -np.inf)

    def priority(cut):
        return (
            int(((before <= cut) & (positive > cut)).sum()),
            -int((earlier > cut).sum()),
            -int((timeout > cut).sum()),
            -abs(cut),
        )

    return float(max(np.unique(np.r_[low, values]), key=priority))


def calibrate(panel, score):
    require(panel.split == "dev", "Calibration is development-only")
    values = level(score, panel.y >= 0)
    last = values[panel.end]
    positive = last[panel.success]
    timeout = last[~panel.success]
    before = values[panel.before][panel.success]
    earlier = np.full(len(last), -np.inf)
    np.maximum.at(earlier, panel.episode[panel.early], values[panel.early])
    cut = threshold(positive, before, timeout, earlier)
    return dict(cut=cut, reject=selective(positive, np.r_[before, timeout], cut))


def calibrate_questions(panel, score):
    """Use only the real and reconstruction streams on the development split."""
    require(panel.split == "dev", "Calibration is development-only")
    rules = {}
    for head in range(17):
        limits = []
        for stream in (0, 1):
            idx = panel.grid[stream]
            use = (panel.heads[idx] == head) & (panel.y[idx] >= 0)
            x, y = score[idx][use], panel.y[idx][use]
            limits.append(selective(x[y == 1], x[y == 0], 0.0))
        rules[str(head)] = (
            None if None in limits else [min(row[0] for row in limits), max(row[1] for row in limits)]
        )
    return rules
