"""Post hoc limits on scalar recalibration of fixed whole-task margins.

No score, cutoff, case identifier or model update leaves this calculation.
The bounds are optimistic counts for these observations, never prospective estimates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import heapq
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ceiling(left, right):
    """A strict 'yes above c' can read the pair exactly iff left <= c < right."""
    a, b = np.asarray(left), np.asarray(right)
    require(a.ndim == 1 and a.shape == b.shape and np.isfinite([a, b]).all(), "Invalid pair")
    intervals = sorted((x, y) for x, y in zip(a, b, strict=True) if x < y)
    # Partition intervals into non-overlapping chains. No cutoff hits two in a chain.
    heap = []
    for x, y in intervals:
        length = 0
        if heap and heap[0][0] <= x:
            _, length = heapq.heappop(heap)
        heapq.heappush(heap, (y, length + 1))
    # Independent lower bound. A maximum overlap is attained at a left endpoint.
    attained = max((int(((a <= c) & (c < b)).sum()) for c in np.unique(a)), default=0)
    require(attained == len(heap), "Cutoff bound and attainable count disagree")
    sizes = Counter(length for _, length in heap)
    return {
        "rising": len(intervals),
        "ceiling": attained,
        "chain_lengths": {str(k): count for k, count in sorted(sizes.items())},
    }


def bound(left, right, tasks):
    stats = ceiling(left, right)
    stats["at_zero"] = int(((left <= 0) & (right > 0)).sum())
    stats["per_task_ceiling"] = sum(
        ceiling(left[tasks == k], right[tasks == k])["ceiling"] for k in range(10)
    )
    return stats


def audit(key, truth, raw, summary):
    real = key[:, 3] == 0
    data = key[real]
    y = truth[real]
    complete = np.all(y != 0, axis=1)
    attempts, inverse = np.unique(data[:, 0], return_inverse=True)
    end = np.flatnonzero(data[:, 5] == 0)
    before = np.flatnonzero(data[:, 5] == 1)
    require(len(attempts) == summary["attempts"], "Wrong number of attempts")
    for ix in (before, end):
        require(np.array_equal(attempts, data[ix, 0]), "Expected one ordered observation per attempt")
    require(np.all(data[before, 2] + 1 == data[end, 2]), "Pair is not adjacent")
    early = data[:, 2] < data[end[inverse], 2]
    require(
        np.array_equal(early, data[:, 5] != 0) and not complete[early].any(), "Unexpected success clock"
    )
    require(np.all(data[:, 1] == data[end[inverse], 1]), "Task changed within an episode")
    ok = complete[end]
    tasks = data[end[ok], 1]
    require(np.isin(tasks, np.arange(10)).all(), "Unexpected task")
    output = {}
    for name in ("rgb", "both", "history", "combined", "hardq"):
        score = np.where(y >= 0, raw[name][real], np.inf).min(1)
        require(np.isfinite(score).all(), "Nonfinite input")
        prior_max = np.full(len(end), -np.inf)
        np.maximum.at(prior_max, inverse[early], score[early])
        b = score[end[ok]]
        adjacent = bound(score[before[ok]], b, tasks)
        first = bound(prior_max[ok], b, tasks)
        ref = summary["methods"][name]
        require(ref["zero"]["successes"] == len(tasks), "Wrong denominator")
        require(ref["zero"]["pair"][1][2] == adjacent["at_zero"], "Adjacent mismatch")
        require(ref["rank"]["higher"] == adjacent["rising"], "Ordering mismatch")
        require(ref["zero"]["first_at_T"] == first["at_zero"], "Alarm history mismatch")
        output[name] = {"adjacent": adjacent, "first": first}
    return {"successes": len(tasks), "readers": output}


def main(args):
    from check_kit import HERE, digest, load, original_scores, save

    root = HERE / "numbers"
    lock = load(root / "lock.json")
    commitment = digest(root / "lock.json")
    result = {"commitment": commitment, "post_hoc": True, "panels": {}}
    for split in ("dev", "test", "prospective"):
        summary = load(root / split / "summary.json")
        require(summary["commitment"] == commitment, "Wrong reader lock")
        key, truth, raw = original_scores(
            split, summary, lock, args.scores, args.models, include_members=True
        )
        result["panels"][split] = audit(key, truth, raw, summary)
    save(args.out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("scores", "models", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    main(parser.parse_args())
