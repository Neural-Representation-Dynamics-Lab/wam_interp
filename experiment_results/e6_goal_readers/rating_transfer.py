"""A small, fixed logistic regression on four grade distributions.

Each feature vector uses scores from a single observation history. Paired
history indices i-1 and i are used to audit timing, never as input together.
The exact limits on discrete symbols do not apply to the continuous features.
"""
from __future__ import annotations

import numpy as np

from grade_limit import require

ORDER = ("ia", "rr", "r1", "jv")
METHODS = ("jv", "end", "end_strict", "pair", "pair_strict")
FIELDS = ("success", "timeout", "tp", "fp", "exact", "early_success", "early_timeout")
SEED = 19122026
DRAWS = 10000


def features(raw):
    """raw maps each reader name to [..., 2] arrays of [digit, expectation]."""
    require(set(raw) == set(ORDER))
    x = np.stack([np.asarray(raw[k], dtype=float) for k in ORDER], axis=-2)
    require(x.shape[-2:] == (4, 2) and np.isfinite(x).all())
    grade, mean = x[..., 0], x[..., 1]
    require(np.isin(grade, [1, 2, 3, 4, 5]).all() and np.all((mean >= 1-1e-12) & (mean <= 5+1e-12)))
    return np.concatenate([(mean-1)/4, (grade == 5).astype(float)], axis=-1)


def fit(trajectory, success, early):
    """Weighted logistic loss plus half the squared norm of the slopes."""
    positive = trajectory[success, 1]
    timeout = trajectory[~success, 1]
    blocks = [positive, timeout]
    masses = [.5, .5]
    if early:
        blocks.append(trajectory[success, 0])
        masses = [.5, .25, .25]
    require(min(map(len, blocks)) > 1)
    weights = np.concatenate([np.full(len(x), m*len(success)/len(x))
                              for x, m in zip(blocks, masses, strict=True)])
    x = np.column_stack([np.ones(len(weights)), np.concatenate(blocks)])
    y = np.arange(len(weights)) < len(positive)
    penalty = np.diag([0.] + [1.]*(x.shape[1]-1))

    def loss(b):
        t = x @ b
        return weights @ (np.logaddexp(0., t)-y*t) + .5*b @ penalty @ b

    b = np.zeros(x.shape[1])
    for _ in range(60):
        p = 1/(1 + np.exp(-(x @ b)))
        grad = x.T @ ((p-y)*weights) + penalty @ b
        if np.max(np.abs(grad)) < 1e-8:
            break
        h = x.T @ (x*(weights*p*(1-p))[:, None]) + penalty
        step = np.linalg.solve(h, grad)
        old = loss(b)
        for power in range(25):
            trial = b-step/(2**power)
            if loss(trial) <= old+1e-11:
                b = trial
                break
        else:
            raise ArithmeticError("No descent in logistic fit")
    else:
        raise ArithmeticError("Logistic fit failed to converge")
    boundary = np.sort(timeout @ b[1:]+b[0])[-2]
    return dict(intercept=float(b[0]), slopes=b[1:].tolist(), strict_logit=float(boundary),
                n_positive=len(positive), n_timeout=len(timeout), objective=float(loss(b)))


def predict(x, fitted):
    require(x.shape[-1] == 8 and np.isfinite(x).all())
    calls = {"jv": x[..., 7] == 1}
    for key in ("end", "pair"):
        f = fitted[key]
        z = x @ np.array(f["slopes"]) + f["intercept"]
        calls[key] = z >= 0
        calls[key+"_strict"] = z > f["strict_logit"]
    return calls


def resampling():
    rng = np.random.default_rng(SEED)
    yield "starts", rng.multinomial(6, np.full(6, 1/6), size=(DRAWS, 10)).reshape(DRAWS, 60)
    yield "tasks", np.repeat(rng.multinomial(10, np.full(10, .1), size=DRAWS), 6, axis=1)


def ratios(m):
    p, n, tp, fp, exact, early, _ = np.moveaxis(m, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(balanced=.5*(tp/p + 1-fp/n), fpr=fp/n,
                    adjacent=.5*(tp/p + 1-early/p), exact=exact/p)


def summarize(groups):
    def interval(draws, point):
        finite = draws[np.isfinite(draws)]
        ci = np.quantile(finite, [.025, .975]).tolist() if len(finite) >= .95*DRAWS else None
        return dict(point=float(point), valid=len(finite), ci95=ci)

    data = np.asarray([groups[k] for k in METHODS])
    require(data.shape == (5, 60, 7) and data.dtype.kind in "iu")
    base = data.sum(1)
    metrics = ratios(base)
    result = {key: dict(counts=dict(zip(FIELDS, base[i].tolist(), strict=True)))
              for i, key in enumerate(METHODS)}
    for scope, sampled in resampling():
        draws = ratios(sampled @ data)
        for i, key in enumerate(METHODS):
            stats = {k: interval(v[i], metrics[k][i]) for k, v in draws.items()}
            if key != "jv":
                for k, v in draws.items():
                    stats[k+"_diff"] = interval(v[i]-v[0], metrics[k][i]-metrics[k][0])
            result[key][scope] = stats
    return result


def crossfit(executions, outcomes, starts):
    x = features(executions)
    require(x.shape == (600, 2, 8))
    y = np.asarray(outcomes)
    require(y.shape == (600,) and np.isin(y, [0, 1]).all() and y.sum() == 506)
    y = y.astype(bool)
    g = np.asarray(starts)
    require(g.shape == y.shape and np.array_equal(np.bincount(g), np.full(60, 10)))

    def train(mask):
        return {key: fit(x[mask], y[mask], key == "pair") for key in ("end", "pair")}

    folds = []
    groups = {k: np.zeros((60, 7), dtype=np.int64) for k in METHODS}
    for task in range(10):
        test = g//6 == task
        folds.append(train(~test))
        truth = y[test]
        for key, call in predict(x[test], folds[-1]).items():
            before, after = call.T
            rows = np.stack([truth, ~truth, truth & after, ~truth & after, truth & ~before & after,
                             truth & before, ~truth & before], axis=1)
            np.add.at(groups[key], g[test], rows)
    groups = {k: v.tolist() for k, v in groups.items()}
    final = train(np.ones_like(y))
    return dict(groups=groups, results=summarize(groups), folds=folds, fitted=final,
                seed=SEED, draws=DRAWS, order=list(ORDER))


def apply_binary(values, labels, fitted):
    truth = np.asarray(labels)
    x = features(values)
    require(x.ndim == 2 and truth.shape == (len(x),) and set(truth) == {0, 1})
    results = {}
    for k, pred in predict(x, fitted).items():
        tn, fp, fn, tp = np.bincount(2*truth.astype(int)+pred, minlength=4).tolist()
        results[k] = dict(tp=tp, fp=fp, tn=tn, fn=fn, balanced=.5*(tp/(fn+tp)+tn/(tn+fp)),
                          fpr=fp/(tn+fp), meets=50*fp <= fp+tn and 10*(tp*(tn+fp)+tn*(tp+fn)) >= 17*(tn+fp)*(tp+fn))
    return results
