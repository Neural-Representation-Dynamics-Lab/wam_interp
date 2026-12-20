"""Separate contact, joint and spatial failures, using physics only for stratification."""

from __future__ import annotations

import numpy as np

from cohorts import require
from decision import level, calls


def violated(margins):
    # Physical support height and stove switch are inclusive. The remaining
    # channels use strict tests. Missing margins indicate inapplicable tests.
    fail = margins <= 0.0
    fail[..., [5, 7]] = margins[..., [5, 7]] < 0.0
    return fail


def group(margins):
    failed = violated(margins)
    kinds = [failed[..., :6].any(), failed[..., 6:8].any(), failed[..., 8].any()]
    require(any(kinds), "Successful scene supplied instead of a near miss")
    if sum(kinds) > 1:
        return "mixed"
    if kinds[1]:
        return "joint_or_switch"
    if kinds[2]:
        return "contact"
    # For two pots the minimum across pots is already the limiting margin.
    distance = max(0.0, float(-np.nanmin(margins[..., :6])))
    if distance <= 2.0:
        return "spatial_up_to_2mm"
    if distance <= 10.0:
        return "spatial_2_to_10mm"
    return "spatial_over_10mm"


def stratify(panel, geometry):
    labels = []
    for i, case in enumerate(panel.ids):
        if not panel.success[i]:
            labels.append("timeout")
            continue
        with np.load(geometry / f"{case:05d}.npz", allow_pickle=False) as z:
            require(
                np.array_equal(z["t"][-2:], panel.key[[panel.before[i], panel.end[i]], 2]),
                "Incorrect physical times",
            )
            m = z["margins"][-2:]
            require(np.array_equal(violated(m).any(-1), z["labels"][-2:] == 0), "Constraint sign mismatch")
            labels.append(group(m[0]))
    return np.asarray(labels)


def by_group(panel, score, labels):
    values = level(score, panel.y >= 0)
    answer = calls(values, (0.0, 0.0))
    report = {}
    for name in np.unique(labels[panel.success]):
        use = labels == name
        before, after = panel.before[use], panel.end[use]
        codes = answer[before] * 2 + answer[after]
        report[str(name)] = dict(
            attempts=len(before),
            higher=int((values[after] > values[before]).sum()),
            pair=np.bincount(codes, minlength=4).reshape(2, 2).tolist(),
            by_task=np.bincount(panel.task[use], minlength=10).tolist(),
        )
    return report
