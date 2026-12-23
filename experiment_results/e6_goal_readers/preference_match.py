"""Paired preference checks that give a fixed generator ranking no advantage.

Uses only the completed public rating run. No model receives these fields.
"""

from collections import Counter
from itertools import combinations

import numpy as np


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def inputs(rows, groups, estimates):
    """Return two score gaps and the signed vote share for a canonical generator pair."""
    from replay_transfer import RAPID, key

    details = {}
    for row in rows:
        kinds = sorted(set(row["prompt_tags"]) & {"GR1 Behavior", "GR1 Environment", "GR1 Object"})
        check(len(kinds) == 1, "Unknown category")
        for side in (1, 2):
            uid = key(RAPID, row[f"video{side}"])
            item = (row[f"model{side}"], row["prompt"], kinds[0])
            check(details.setdefault(uid, item) == item, "Clip identity changed")
    check(len(details) == len(estimates) == 3256, "Missing clips")
    check(all(np.shape(estimates[a]) == (2,) and np.isfinite(estimates[a]).all() for a in details),
          "The comparison needs both grades for every clip")
    panel = []
    for root, pairs in sorted(groups.items()):
        scores = {}
        _, command, kind = details[root]
        for left, right, vote in pairs:
            x, y = details[left], details[right]
            check(x[1:] == y[1:] == (command, kind) and x[0] != y[0], "Mixed matchup")
            gap = np.subtract(estimates[left], estimates[right])
            if x[0] > y[0]:
                x, y, vote, gap = y, x, 1.0 - vote, -gap
            names = (x[0], y[0])
            check(names not in scores, "Repeated matchup")
            scores[names] = (vote - .5, *gap)
        panel.append((command, kind, scores))
    return panel


def sign(x):
    return np.where(abs(x) <= 1e-9, 0, np.sign(x)).astype(int)


def counts(a, b):
    """Columns cover total, vote ties, joint ranks, and strict winner patterns."""
    d = sign(a - b)
    order = d[:, 1:] * d[:, [0]]
    ix = 3 * (order[:, 0] + 1) + order[:, 1] + 1
    one = np.ones(len(a), int)
    old, new = sign(a), sign(b)
    i = old[:, 1:] * old[:, [0]]
    j = new[:, 1:] * new[:, [0]]
    cases = [(i == 1) & (j == 1), (i == -1) & (j == -1),
             i * j == -1, i * j == 0]
    full = np.column_stack([one, d[:, 0] == 0, np.eye(9, dtype=int)[ix], *cases])
    rev = old[:, 0] * new[:, 0] == -1
    return np.stack([full, full * rev[:, None]], axis=1)


def credit(x):
    table = x[..., 2:11].reshape(*x.shape[:-1], 3, 3)
    n = x[..., 0]
    check((n > 0).all(), "Empty resample")
    hard = (table.sum(axis=-1) @ np.array([0., .5, 1.])) / n
    soft = (table.sum(axis=-2) @ np.array([0., .5, 1.])) / n
    return np.stack((hard, soft, soft-hard), axis=-1)


def describe(x):
    return dict(contrasts=int(x[0]), same_share=int(x[1]), credit=credit(x).tolist(),
                ranking=x[2:11].reshape(3, 3).tolist(), winners=x[11:].reshape(4, 2).tolist())


def analyze(panel):
    names = sorted({pair for _, _, scores in panel for pair in scores})
    models = sorted({m for pair in names for m in pair})
    check(len(names) == 325 and len(models) == 26 and len(panel) == 126, "Roster")
    freq = Counter(text for text, _, _ in panel)
    kinds = np.array([kind for _, kind, _ in panel])
    ids = {pair: i for i, pair in enumerate(names)}
    total = np.zeros((325, 2, 19), dtype=np.int64)
    loc = []
    pairs = []
    for i, j in combinations(range(len(panel)), 2):
        if kinds[i] != kinds[j]:
            continue
        a, b = panel[i][2], panel[j][2]
        common = sorted(a.keys() & b.keys())
        z = counts(np.array([a[k] for k in common]), np.array([b[k] for k in common]))
        total[[ids[k] for k in common]] += z
        loc.append(z.sum(axis=0))
        pairs.append((i, j))
    loc = np.stack(loc)
    a, b = np.array(pairs).T
    full = total.sum(axis=0)
    check(np.array_equal(full, loc.sum(axis=0)), "Grouping failure")
    drop = np.stack([total[[m not in k for k in names]].sum(axis=0) for m in models])
    check(np.array_equal(drop.sum(axis=0), 24 * full), "Generator exclusions")
    single = np.array([freq[text] == 1 for text, _, _ in panel])
    check(single.sum() == 124, "Shared command")
    one = loc[single[a] & single[b]].sum(axis=0)
    rng = np.random.default_rng(19122026)
    mult = np.zeros((10000, len(panel)), dtype=np.int16)
    by = {}
    for cat in sorted(set(kinds)):
        use = kinds == cat
        n = int(use.sum())
        mult[:, use] = rng.multinomial(n, np.full(n, 1 / n), size=len(mult))
        by[cat] = loc[use[a]].sum(axis=0)
    # Distinct real inputs appear with product multiplicity, no comparison to self.
    packed = loc.reshape(len(a), -1).astype(float)
    boot = []
    for w in np.split(mult, 25):
        mass = w[:, a] * w[:, b]
        boot.append(credit((mass @ packed).reshape(len(w), 2, 19)))
    draws = np.concatenate(boot)
    out = dict(input_pairs=len(pairs), seed=19122026, draws=len(draws))
    for k, key in enumerate(("all", "reversals")):
        out[key] = dict(overall=describe(full[k]), unique_command=describe(one[k]),
                        category={q: describe(x[k]) for q, x in by.items()},
                        ci95=np.quantile(draws[:, k], [.025, .975], axis=0).T.tolist(),
                        omit_generator=np.sort(credit(drop[:, k]), axis=0).T.tolist())
    return out
