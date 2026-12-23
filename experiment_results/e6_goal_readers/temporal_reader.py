"""Control for variation in appearance using scores from the same clip.

As in change_reader.py the opening truth is known. Columns in pictures are
v01, v23 and v24 for one condition. Time runs along the second axis (0,4,8).
"""
from __future__ import annotations

import numpy as np

from change_reader import ALGORITHMS, check, learner, threshold

FAMILIES = ("endpoint", "two", "three", "differences")


def design(family, pictures, selected, opening):
    check(family in FAMILIES, "Unexpected feature set")
    q = np.asarray(pictures, dtype=float)
    selected = np.asarray(selected, dtype=float)
    initial = np.asarray(opening, dtype=int)
    check(q.shape == (len(initial), 3, 3) and initial.shape == selected.shape == (len(q),),
          "Expected three aligned images")
    check(np.isin(initial, (0, 1)).all() and np.isfinite(q).all() and np.isfinite(selected).all(),
          "Invalid score")
    direction = 1 - 2*initial
    start, mid, end = (q*direction[:, None, None]).transpose(1, 0, 2)
    fields = [initial]
    if family != "differences":
        fields.extend([end, selected*direction])
    if family == "endpoint":
        return np.column_stack(fields)
    if family in ("two", "three"):
        fields.append(start)
    if family == "three":
        fields.append(mid)
    changes = [end - start]
    if family in ("three", "differences"):
        changes += [mid - start, end - mid]
    for value in changes:
        fields += [value, value.mean(axis=1), value.std(axis=1)]
    return np.column_stack(fields)


def conservative(prob, change):
    """Require >= 90% precision and at least ten detections, or never fire."""
    order = np.argsort(-prob, kind="stable")
    p = prob[order]
    indices = np.r_[np.flatnonzero(np.diff(p)), len(p)-1]
    calls = indices + 1
    tp = change[order].cumsum()[indices]
    eligible = np.flatnonzero((10*tp >= 9*calls) & (calls >= 10))
    if not len(eligible):
        return {"cut": None, "calls": 0, "true": 0}
    # More detections and then fewer errors. Each tie block has a distinct size.
    i = max(eligible, key=lambda j: (tp[j], -calls[j], p[indices[j]]))
    return {"cut": float(p[indices[i]]), "calls": int(calls[i]), "true": int(tp[i])}


def tune(pictures, selected, opening, outcome, task):
    from sklearn.metrics import average_precision_score
    from threadpoolctl import threadpool_limits

    change = np.asarray(outcome != opening, dtype=int)
    check(change.shape == opening.shape == task.shape, "Misaligned development labels")
    trials = {}
    with threadpool_limits(1):
        for family in FAMILIES:
            x = design(family, pictures, selected, opening)
            for alg in ALGORITHMS:
                score = np.full(len(x), np.nan)
                for held in np.unique(task):
                    use = task == held
                    fit = learner(alg).fit(x[~use], change[~use])
                    score[use] = fit.predict_proba(x[use])[:, 1]
                trials[family+"-"+alg] = {
                    **threshold(score, change),
                    "conservative": conservative(score, change),
                    "ap": float(average_precision_score(change, score)),
                    "brier": float(np.mean((score-change)**2)),
                }

    def best(families):
        def key(label):
            row = trials[label]
            return -row["f1"], -row["ap"], row["brier"], label

        return min((k for k in trials if k.split("-")[0] in families), key=key)

    return dict(trials=trials, chosen={
        "temporal": best(["two", "three"]),
        "endpoint": best(["endpoint"]),
        "differences": best(["differences"]),
    })


def fit_rules(spec, pictures, selected, opening, outcome):
    from threadpoolctl import threadpool_limits

    change = np.asarray(opening != outcome, dtype=int)
    out = {}
    with threadpool_limits(1):
        for key, name in spec["chosen"].items():
            family, alg = name.split("-")
            out[key] = learner(alg).fit(design(family, pictures, selected, opening), change)
    return out


def infer(spec, fitted, pictures, selected, opening):
    from threadpoolctl import threadpool_limits

    out = {}
    with threadpool_limits(1):
        for key, name in spec["chosen"].items():
            family = name.split("-")[0]
            x = design(family, pictures, selected, opening)
            p = fitted[key].predict_proba(x)[:, 1]
            ref = spec["trials"][name]
            for tag, cutoff in (("", ref["cut"]), ("_strict", ref["conservative"]["cut"])):
                call = np.zeros(len(x), dtype=int) if cutoff is None else (p >= cutoff).astype(int)
                out[key+tag] = dict(probability=p, endpoint=np.bitwise_xor(opening, call), call=call)
    return out
