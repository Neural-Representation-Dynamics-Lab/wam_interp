"""Cluster bootstrap and agreement statistics. Degenerate inputs raise; nothing returns NaN."""
import numpy as np

REPS, SEED = 10000, 20261205
CI = (f"percentile 95%, cluster bootstrap over episodes' clusters (ID: task x init, OOD: variant; seeds nested), "
      f"stratified by task, {REPS} reps")
DESCRIPTIVE = "none: descriptive (A6)"


def _check(vals):
    vals = np.asarray(vals, float)
    if not len(vals) or not np.isfinite(vals).all():
        raise ValueError("bootstrap needs finite values")
    return vals


def _clusters(vals, clusters, strata, reduce):
    """Per cluster, reduce (mean or sum) over its episodes (seeds): [G, ...], and the clusters' strata [G]."""
    keys = sorted(set(zip(strata, clusters)), key=str)
    pairs = list(zip(strata, clusters))
    return np.stack([reduce(vals[[p == k for p in pairs]], 0) for k in keys]), np.array([str(k[0]) for k in keys])


def _draws(rows, st):
    """[R, d] sums of cluster rows [G, d], clusters resampled with replacement within their stratum."""
    rng = np.random.default_rng(SEED)
    out = np.zeros((REPS, rows.shape[1]))
    for s in sorted(set(st)):
        m = rows[st == s]  # [G_s, d]
        out += m[rng.integers(len(m), size=(REPS, len(m)))].sum(1)  # [R, d]
    return out


def boot(vals, clusters, strata):
    vals = _check(vals)
    means, st = _clusters(vals, clusters, strata, np.mean)
    draws = _draws(means[:, None], st)[:, 0] / len(means)  # [R]
    return {"value": float(means.mean()), "n": len(vals), "n_clusters": len(means),
            "ci": np.quantile(draws, [.025, .975]).tolist(), "ci_type": CI}


def boot_sums(parts, clusters, strata, fn):
    """Cluster bootstrap of fn(sums [R, d]) -> [R], a statistic of the column sums of per-episode parts [n, d]."""
    parts = _check(parts)
    sums, st = _clusters(parts, clusters, strata, np.sum)
    draws = _check(fn(_draws(sums, st)))  # [R]; a replicate without the statistic defined raises
    return {"value": float(fn(sums.sum(0)[None])[0]), "n": len(parts), "n_clusters": len(sums),
            "ci": np.quantile(draws, [.025, .975]).tolist(), "ci_type": CI}


def describe(vals, clusters, strata):
    vals = _check(vals)
    means, _ = _clusters(vals, clusters, strata, np.mean)
    return {"value": float(means.mean()), "n": len(vals), "n_clusters": len(means), "ci": None, "ci_type": DESCRIPTIVE}


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not len(a) or a.shape != b.shape:
        raise ValueError("kappa needs two equal, nonempty label sets")
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    if pe == 1:
        raise ValueError("kappa undefined: both labelers constant and equal")
    return float((po - pe) / (1 - pe))


def table(label, truth):
    """2x2 counts, plus kappa when it is defined (otherwise None with the reason)."""
    label, truth = np.asarray(label, bool), np.asarray(truth, bool)
    out = {"tp": int((label & truth).sum()), "fp": int((label & ~truth).sum()),
           "fn": int((~label & truth).sum()), "tn": int((~label & ~truth).sum()), "n": len(label)}
    same = len(label) == 0 or (label.all() and truth.all()) or not (label.any() or truth.any())
    out["kappa"] = None if same else kappa(label, truth)
    if same:
        out["kappa_reason"] = "undefined: no chunks, or both labelers constant and equal"
    return out


def balanced(label, truth):
    """Balanced accuracy and false-positive rate of label vs truth; raises without both classes."""
    label, truth = np.asarray(label, bool), np.asarray(truth, bool)
    if truth.all() or not truth.any():
        raise ValueError("balanced accuracy needs both classes")
    fpr = float(label[~truth].mean())
    return float((label[truth].mean() + 1 - fpr) / 2), fpr


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or x.std() == 0 or y.std() == 0:
        raise ValueError("correlation needs equal shapes and nonzero variance")
    return float(np.corrcoef(x, y)[0, 1])


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("direction undefined for a zero displacement")
    return float(np.dot(a, b) / (na * nb))
