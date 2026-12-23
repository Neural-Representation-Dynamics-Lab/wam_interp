"""Calibration, a "can't tell" band and switch timing, all on saved margins (CPU).

Calibration and the band are cross-fitted by physical start: fit on the test rollouts of one initial state, apply to
the other, so no fitted number sees the frames it is scored on. The band is the narrowest |p - 0.5| >= d whose
answered frames reach ACC on the fitting half (AutoEval deploys a detector only above 95% held-out accuracy)."""
import numpy as np
from sklearn.linear_model import LogisticRegression

ACC = 0.95
BINS = 10


def platt(m, y):
    lr = LogisticRegression(C=1e6).fit(m[:, None], y)
    return lambda x: lr.predict_proba(np.asarray(x)[:, None])[:, 1]


def band(p, y):
    """Smallest d in [0, 0.5) with accuracy >= ACC on |p - .5| >= d; 0.5 (answer nothing) if none."""
    for d in np.linspace(0, 0.49, 50):
        a = np.abs(p - 0.5) >= d
        if a.sum() >= 20 and ((p[a] > 0.5) == y[a]).mean() >= ACC:
            return float(d)
    return 0.5


def ece(p, y):
    b = np.minimum((p * BINS).astype(int), BINS - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(BINS) if (b == k).any()))


def crossfit(m, y, fold):
    """fold [n] in {0, 1} -> calibrated p [n], band d per example [n]."""
    p, d = np.zeros(len(m)), np.zeros(len(m))
    for f in (0, 1):
        fit, app = fold != f, fold == f
        cal = platt(m[fit], y[fit])
        p[app] = cal(m[app])
        d[app] = band(cal(m[fit]), y[fit])
    return p, d


def report(m, y, fold):
    p, d = crossfit(m, y, fold)
    ans = np.abs(p - 0.5) >= d
    return {"ece_raw": ece(1 / (1 + np.exp(-m)), y), "ece_calibrated": ece(p, y),
            "mean_yes_raw": float((m > 0).mean()), "mean_yes_true": float(y.mean()),
            "answered": float(ans.mean()), "acc_answered": float(((p > 0.5) == y)[ans].mean()) if ans.any() else None,
            "cant_tell": int((~ans).sum())}


def timing(rs, ex, yes):
    """Per (rollout, unit) whose label rises once: |first Yes step - true rise step| vs a center-frame guess. A reader
    that never says Yes has infinite error."""
    err, base = [], []
    for k in np.unique(ex["r"]):
        r = rs[k]
        for u in np.unique(ex["u"][ex["r"] == k]):
            rise = np.flatnonzero(~r.y_all[:-1, u] & r.y_all[1:, u]) + 1
            if len(rise) != 1 or r.y_all[0, u]:
                continue
            idx = np.flatnonzero((ex["r"] == k) & (ex["u"] == u))
            idx = idx[np.argsort(ex["i"][idx])]
            st = r.steps[ex["i"][idx]]
            hit = np.flatnonzero(yes[idx])
            err.append(abs(st[hit[0]] - rise[0]) if len(hit) else np.inf)
            base.append(abs(st[len(st) // 2] - rise[0]))
    err, base = np.array(err), np.array(base)
    out = {"n": len(err)}
    for name, e in (("reader", err), ("center_frame", base)):
        out[name] = {"median": float(np.median(e)) if len(e) else None,
                     **{f"within_{w}": float((e <= w).mean()) if len(e) else None for w in (1, 3, 5)}}
    return out


def qthresh(m, y, q, fold):
    """Per-question threshold, cross-fitted by start: the cut that maximizes BA per question on one start, applied to
    the other (0 where the fitting half has one class). Returns shifted margins m - t [n]."""
    t = np.zeros(len(m))
    for f in (0, 1):
        for s in np.unique(q):
            fit, app = (fold != f) & (q == s), (fold == f) & (q == s)
            if len(np.unique(y[fit])) < 2:
                continue
            c = np.unique(m[fit])
            bas = [(m[fit][y[fit]] > x).mean() + (m[fit][~y[fit]] <= x).mean() for x in c]
            t[app] = c[int(np.argmax(bas))]
    return m - t
