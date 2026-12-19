"""Optional simulator-anchored change reader.

Each record holds 26 already calibrated visual margins for ONE requirement at
an endpoint, its value in the simulator at the opening and (for fitting only)
the verified endpoint condition and the task used for withholding examples.
The columns follow FIELDS. Zero is each image reader's operating boundary.
Fitting uses NumPy, scikit-learn and threadpoolctl. No simulator dependencies.
"""
from __future__ import annotations

import numpy as np

FIELDS = tuple(f"v{i:02d}" for i in range(1, 26)) + ("selected",)
FAMILIES = {
    "minimal": ("selected",),
    "small": ("v01", "v06", "v23", "v24", "selected"),
    "all": FIELDS,
    "direct": FIELDS,
}
ALGORITHMS = ("log03", "log30", "tree")


def check(test, why):
    if not test:
        raise ValueError(why)


def features(name, margins, opening):
    """The direct control fits endpoint status from the image alone."""
    margins = np.asarray(margins, dtype=np.float64)
    opening = np.asarray(opening, dtype=np.int64)
    check(opening.ndim == 1 and np.isin(opening, (0, 1)).all(), "Nonbinary opening")
    check(margins.shape == (opening.size, len(FIELDS)) and np.isfinite(margins).all(),
          "Need one finite input per visual reader")
    z = margins[:, [FIELDS.index(k) for k in FAMILIES[name]]]
    if name == "direct":
        return z
    return np.column_stack([opening, (1-2*opening[:, None])*z])


def learner(algorithm):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    check(algorithm in ALGORITHMS, "Unknown learner")
    seed = 18122026
    if algorithm == "tree":
        return HistGradientBoostingClassifier(
            learning_rate=.08, max_iter=60, max_leaf_nodes=7, min_samples_leaf=40,
            l2_regularization=1, early_stopping=False, random_state=seed,
        )
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=.03 if algorithm == "log03" else .3, max_iter=2000,
        solver="lbfgs", random_state=seed,
    ))


def threshold(prob, change):
    """Test only complete ties. Maximize F1, then precision, then cutoff."""
    prob = np.asarray(prob, dtype=float)
    change = np.asarray(change, dtype=int)
    check(prob.shape == change.shape and prob.ndim == 1 and change.sum(), "Need events")
    check(np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all(), "Invalid score")
    check(np.isin(change, (0, 1)).all(), "Invalid change field")
    order = np.argsort(-prob, kind="stable")
    s = prob[order]
    stops = np.r_[np.flatnonzero(np.diff(s)), len(s)-1]
    true = change[order].cumsum()[stops]
    n = stops+1
    precision = true/n
    f1 = 2*true/(change.sum()+n)
    i = np.lexsort((-s[stops], -precision, -f1))[0]
    return dict(cut=float(s[stops[i]]), f1=float(f1[i]), precision=float(precision[i]),
                true=int(true[i]), calls=int(n[i]))


def predicted_change(model, x, opening, direct=False):
    p = model.predict_proba(x)[:, 1]
    return np.where(opening == 1, 1-p, p) if direct else p


def select(margins, opening, outcome, task):
    """Leave one task out at a time for tuning. No held evaluation data."""
    from sklearn.metrics import average_precision_score
    from threadpoolctl import threadpool_limits

    opening = np.asarray(opening, dtype=int)
    outcome = np.asarray(outcome, dtype=int)
    task = np.asarray(task)
    check(opening.shape == outcome.shape == task.shape and np.isin(outcome, (0, 1)).all(),
          "Bad selection arrays")
    change = (outcome != opening).astype(int)
    trials = {}
    with threadpool_limits(1):
        for family in FAMILIES:
            direct = family == "direct"
            features_all = features(family, margins, opening)
            target = outcome if direct else change
            for algorithm in ALGORITHMS:
                prob = np.full(len(task), np.nan)
                for held in np.unique(task):
                    mask = task == held
                    model = learner(algorithm).fit(features_all[~mask], target[~mask])
                    prob[mask] = predicted_change(model, features_all[mask], opening[mask], direct)
                trials[family+"-"+algorithm] = {
                    **threshold(prob, change),
                    "ap": float(average_precision_score(change, prob)),
                    "brier": float(np.mean((prob-change)**2)),
                }

    def winner(direct):
        def order(name):
            v = trials[name]
            return -v["f1"], -v["ap"], v["brier"], name
        return min((k for k in trials if k.startswith("direct-") == direct), key=order)

    return dict(trials=trials, winner=winner(False), direct=winner(True))


def refit(spec, margins, opening, outcome):
    """Train the two selected heads and return fitted objects in memory."""
    from threadpoolctl import threadpool_limits

    opening = np.asarray(opening, dtype=int)
    outcome = np.asarray(outcome, dtype=int)
    fitted = {}
    with threadpool_limits(1):
        for key in ("winner", "direct"):
            family, algorithm = spec[key].split("-")
            x = features(family, margins, opening)
            target = outcome if key == "direct" else (outcome != opening).astype(int)
            fitted[key] = learner(algorithm).fit(x, target)
    return fitted


def apply(spec, fitted, margins, opening):
    """No endpoint truth, metadata, plan clock or future action in this call."""
    from threadpoolctl import threadpool_limits

    opening = np.asarray(opening, dtype=int)
    out = {}
    with threadpool_limits(1):
        for key, model in fitted.items():
            label = spec[key]
            x = features(label.split("-")[0], margins, opening)
            prob = predicted_change(model, x, opening, key == "direct")
            event = prob >= spec["trials"][label]["cut"]
            out[key] = dict(probability=prob, endpoint=np.bitwise_xor(event, opening))
            if key == "direct":
                out["image_only"] = dict(probability=prob, endpoint=(model.predict_proba(x)[:, 1] >= .5).astype(int))
    return out
