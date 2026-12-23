"""Paired checks of four fixed rating models on generated manipulation videos.

The arrays have one row per released movie in the same order. Match within
source and task as a diagnostic. There is no assumption of a shared start.
"""
from collections import Counter, defaultdict

import numpy as np

from grade_limit import report, require

READERS = ("ia", "rr", "r1", "jv")
SEED = 19122026
DRAWS = 10000


def replications(groups):
    distinct = sorted(set(groups))
    positions = {g: i for i, g in enumerate(distinct)}
    index = np.array([positions[g] for g in groups])
    counts = np.zeros((DRAWS, len(distinct)), dtype=np.int16)
    rng = np.random.default_rng(SEED)
    for source in sorted({k[0] for k in distinct}):
        ids = [i for i, key in enumerate(distinct) if key[0] == source]
        counts[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=DRAWS)
    return index, counts


def interval(point, draws):
    finite = draws[np.isfinite(draws)]
    ci = np.quantile(finite, [.025, .975]).tolist() if len(finite) >= .95*DRAWS else None
    return dict(point=float(point), valid=len(finite), ci95=ci)


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def one_ranking(truth, score, codes, sampled):
    """Tied comparisons get half. Resample entire source-task groups jointly."""
    order = np.argsort(score)
    y = truth[order]
    g = codes[order]
    starts = np.flatnonzero(np.r_[True, np.diff(score[order]) != 0])
    p = np.add.reduceat(y.astype(int), starts)
    n = np.add.reduceat((~y).astype(int), starts)
    wins = int(p @ (np.cumsum(n)-n))
    ties = int(p @ n)
    total = int(p.sum()*n.sum())

    # Aggregate tied counts before resampling. The same groups occur in all
    # models and all panels, including groups with no examples in this panel.
    draws = []
    for offset in range(0, DRAWS, 250):
        w = sampled[offset:offset+250, g].astype(np.int64)
        a = np.add.reduceat(w*y, starts, axis=1)
        b = np.add.reduceat(w*(~y), starts, axis=1)
        half_units = np.sum(a*(2*np.cumsum(b, axis=1)-b), axis=1)
        draws.append(ratio(half_units, 2*a.sum(1)*b.sum(1)))
    draws = np.concatenate(draws)
    auc = (wins+.5*ties)/total

    matched = np.zeros((sampled.shape[1], 2))
    within = [0, 0, 0]
    by_group = defaultdict(list)
    for i, k in enumerate(codes):
        by_group[k].append(i)
    for k, ix in by_group.items():
        labels = truth[ix]
        sub = score[ix]
        pairs = sub[labels, None] - sub[~labels]
        if not pairs.size:
            continue
        right, equal = int((pairs > 0).sum()), int((pairs == 0).sum())
        within[0] += right
        within[1] += equal
        within[2] += pairs.size
        matched[k] = [(right+.5*equal)/pairs.size, 1]
    used = int(matched[:, 1].sum())
    require(used > 0)
    a, b = (sampled @ matched).T
    value = matched[:, 0].sum()/used
    result = dict(wins=wins, ties=ties, pairs=total, auc=interval(auc, draws),
                  equal=interval(value, ratio(a, b)), groups=used, within=within)
    return result, draws


def panels(data):
    g = np.array([v["goal_completed"] for v in data])
    require(dict(Counter(g)) == {0: 267, 1: 337, 2: 196})
    match = np.array([v["agent_match"] == 2 and v["object_correct"] == 2 for v in data])
    realism = np.array([v["interaction_realism"] == 2 for v in data])
    ids = dict(generated=g >= 0, partial=match & (g != 0), lowest=match & (g != 1),
               realistic=match & realism & (g != 0))
    require([int(v.sum()) for v in ids.values()] == [800, 514, 439, 225])
    return g == 2, ids


def summarize(data, grades, means, exclude):
    """grades are integers 1..5. means are the conditional digit means.

    All four runs in the release have aligned digits. Fail explicitly if given
    incomplete runs rather than silently altering the comparison populations.
    """
    require(len(data) == 800 and set(grades) == set(means) == set(READERS))
    truth, masks = panels(data)
    require(exclude.shape == (800,) and exclude.dtype == bool and exclude.sum() == 1)
    groups = [(v["dataset"], v["task"]) for v in data]
    codes, weights = replications(groups)
    require(weights.shape == (DRAWS, 558))
    for k in READERS:
        grade = grades[k]
        require(len(grade) == len(means[k]) == 800)
        require(grade.dtype.kind in "iu" and grade.min() > 0 and grade.max() <= 5)
        require(np.all(np.isfinite(means[k])) and np.all((means[k] >= 1-1e-12) & (means[k] <= 5+1e-12)))
    predictions = {k: np.asarray(means[k], dtype=float) for k in READERS}
    predictions["mean"] = np.mean(np.stack(list(predictions.values())), axis=0)
    answers = {k: grades[k] == 5 for k in READERS}
    answers["mean"] = predictions["mean"] >= 4.5

    def evaluation(label, ix):
        y, g = truth[ix], codes[ix]
        positive, negative = int(y.sum()), int((~y).sum())
        estimates = {}
        out = dict(positive=positive, negative=negative, methods={})
        for method in predictions:
            call = answers[method][ix]
            r, sims = one_ranking(y, predictions[method][ix], g, weights)
            fp, tp = int((call & ~y).sum()), int((call & y).sum())
            den = np.bincount(g[~y], minlength=weights.shape[1])
            num = np.bincount(g[~y & call], minlength=weights.shape[1])
            bad = ratio(weights @ num, weights @ den)
            out["methods"][method] = dict(**r, tp=tp, fp=fp, fpr=interval(fp/negative, bad))
            estimates[method] = dict(fpr=bad, auc=sims)
        if label != "omitting_overlap":
            out["ceilings"] = report(y, {k: grades[k][ix] for k in READERS})
        return out, estimates

    def delta(left, right, a, b, key):
        one = reports[left]["methods"][a][key]["point"]
        two = reports[right]["methods"][b][key]["point"]
        return interval(one-two, draws[left][a][key]-draws[right][b][key])

    reports, draws = {}, {}
    for name, mask in {**masks, "omitting_overlap": masks["partial"] & ~exclude}.items():
        reports[name], draws[name] = evaluation(name, mask)
    contrast = {name: {k: delta("partial", "lowest", name, name, k) for k in ("auc", "fpr")}
                for name in predictions}
    mixture = {name: delta("partial", "partial", "mean", name, "auc") for name in READERS}
    return dict(result=reports, intermediate_minus_lowest=contrast, mean_minus_single=mixture,
                draws=DRAWS, seed=SEED, group_count=weights.shape[1])
