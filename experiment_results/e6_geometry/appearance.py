"""Post hoc appearance comparison on common successes. Original zero-rule margins only.

All tables put ordinary execution in the row and Plus in the column, false then true.
Anonymous resampling blocks pool all five policies at each physical start.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

READERS = ("rgb", "both", "history", "combined", "hardq")
SEED = 20122026
DRAWS = 10_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matrix(pairs):
    require(pairs.ndim == 2 and pairs.shape[-1] == 2 and pairs.dtype == bool, "Binary pairs")
    index = 2 * pairs[:, 0].astype(int) + pairs[:, 1]
    return np.bincount(index, minlength=4).reshape(2, 2).tolist()


def bootstrap(blocks, width):
    """Two-stage selection is unnecessary. Keep both appearances and all policies of a start."""
    v = np.asarray(blocks, dtype=np.int64).reshape(10 * width, 1 + len(READERS))
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(width, size=(DRAWS, 10, width)) + np.arange(10)[None, :, None] * width
    totals = v[sampled.reshape(DRAWS, -1)].sum(1)
    usable = totals[:, 0] > 0
    data = totals[usable]
    diff = {}
    for i, name in enumerate(READERS, 1):
        diff[name] = np.quantile(data[:, i] / data[:, 0], [0.025, 0.975]).tolist() if len(data) else None
    return {"usable": int(usable.sum()), "intervals": diff}


def panel(rows, split, key, truth, scores, width):
    from cohorts import POLICIES

    before, end = (np.flatnonzero((key[:, 3] == 0) & (key[:, 5] == offset)) for offset in (1, 0))
    ids = [i for i, entry in enumerate(rows) if entry["split"] == split]
    require(np.array_equal(key[before, 0], ids) and np.array_equal(key[end, 0], ids), "Incomplete pairs")
    require(np.array_equal(key[before, 2] + 1, key[end, 2]), "Mismatched time")
    require(not np.any((truth[before] != 0).all(1)), "Earlier successes")
    shape = (10, width, len(POLICIES), 2)
    order = np.full(shape, -1, dtype=int)
    for position, case in enumerate(ids):
        r = rows[case]
        at = (r["task"], r["slot"], POLICIES.index(r["model"]), ("idb", "ood").index(r["suite"]))
        require(order[at] == -1 and r["task"] == key[end[position], 1], "Duplicate or wrong task")
        order[at] = position
    require((order >= 0).all(), "Missing policies or appearances")
    for a in order.reshape(-1, 2 * len(POLICIES)):
        for field in ("task", "start", "slot", "init", "rep", "seed"):
            require(len({rows[ids[j]][field] for j in a}) == 1, "Unpaired " + field)
    success = (truth[end] != 0).all(1)[order]
    common = success.all(-1)
    exact = {}
    for name in READERS:
        yes = np.all((truth < 0) | (scores[name] > 0), axis=1)
        exact[name] = ((~yes[before]) & yes[end])[order]

    def summarize(mask):
        return {
            "success": matrix(success[mask]),
            "exact": {k: matrix(v[mask & common]) for k, v in exact.items()},
        }

    groups = {
        name: summarize(np.broadcast_to(np.arange(len(POLICIES)) == i, common.shape))
        for i, name in enumerate(POLICIES)
    }
    all_pairs = summarize(np.ones_like(common))
    values = [common.sum(2)]
    for name in READERS:
        d = exact[name][..., 1].astype(int) - exact[name][..., 0].astype(int)
        values.append((d * common).sum(2))
    blocks = np.stack(values, axis=-1).tolist()
    return dict(
        starts=10 * width,
        contributing=int(common.any(-1).sum()),
        all=all_pairs,
        by_policy=groups,
        blocks=blocks,
        **bootstrap(blocks, width),
    )


def main(args):
    from check_kit import HERE, digest, load, original_scores, save

    data = HERE / "numbers"
    lock = load(data / "lock.json")
    index = args.manifest / "index.json"
    require(digest(index) == load(data / "full_targets.json")["manifest"], "Wrong capture index")
    rows = load(index)
    results = {}
    for split, width in (("prospective", 3), ("test", 2)):
        summary = load(data / split / "summary.json")
        require(summary["commitment"] == digest(data / "lock.json"), "Different commitment")
        key, truth, scores = original_scores(
            split, summary, lock, args.scores, args.models, include_members=True
        )
        results[split] = panel(rows, split, key, truth, scores, width)
    save(
        args.out,
        dict(
            commitment=digest(data / "lock.json"),
            post_hoc=True,
            draws=DRAWS,
            seed=SEED,
            order=list(READERS),
            panels=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "scores", "models", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    main(p.parse_args())
