"""Aggregate counts and paired uncertainty. No individual images or scores are released."""

from __future__ import annotations

from collections import Counter

import numpy as np

from cohorts import require
from decision import assess, calls, confusion, conjunction, level, question_calls

DRAWS = 10_000
RESAMPLE_SEED = 20122026


def histories(panel, answers):
    """Return success-pair codes and earlier calls. The last observation never counts as early."""
    a, b = answers[panel.before], answers[panel.end]
    state = (a.astype(int) + 1) * 3 + b + 1
    early = panel.early
    alarm = np.zeros(len(panel.ids), bool)
    defer = np.zeros_like(alarm)
    regular = np.zeros_like(alarm)
    for out, select in (
        (alarm, answers == 1),
        (defer, answers < 0),
        (regular, (answers == 1) & (panel.key[:, 4] >= 0)),
    ):
        out[panel.episode[early & select]] = True
    return dict(pair=state, alarm=alarm, unknown=defer, planned=regular, final=b)


def summarize_end(panel, answers, overview, group):
    ok = panel.success & group
    ids = panel.end[group]
    pair = overview["pair"][ok]
    matrix = np.bincount(pair, minlength=9).reshape(3, 3)
    adjacent = np.r_[panel.before[ok], panel.end[ok]]
    early = overview["alarm"]
    strict = (overview["final"] == 1) & ~early & ok
    return dict(
        attempts=int(group.sum()),
        successes=int(ok.sum()),
        pair=matrix.tolist(),
        terminal=confusion(panel.full[ids], answers[ids]),
        adjacent=confusion(panel.full[adjacent], answers[adjacent]),
        early=int((early & group).sum()),
        early_success=int((early & ok).sum()),
        early_regular=int((overview["planned"] & group).sum()),
        first_at_T=int(strict.sum()),
        all_observed_correct=int((strict & ~overview["unknown"]).sum()),
    )


def endpoints(panel, score, rule, breakdown=True):
    values = level(score, panel.y >= 0)
    out = {}
    groups = list(panel.groups())
    for kind, bounds in (
        ("zero", (0.0, 0.0)),
        ("tuned", (rule["cut"],) * 2),
        ("selective", rule["reject"]),
    ):
        answers = calls(values, bounds)
        totals = histories(panel, answers)
        out[kind] = {
            name: summarize_end(panel, answers, totals, subset)
            for name, subset in (groups if breakdown else groups[:1])
        }
    use = panel.success
    diff = values[panel.end][use] - values[panel.before][use]
    out["ranking"] = dict(
        higher=int((diff > 0).sum()), tied=int((diff == 0).sum()), lower=int((diff < 0).sum())
    )
    return out


def correspondence(panel, answer, subset):
    """On imag compare with the executed answer key, not with unknown visual truth."""
    output = {}
    for name, grid in zip(("real", "reconstruction", "forecast"), panel.grid, strict=True):
        ix = grid[subset[panel.episode[grid]]]
        a, y = answer[ix], panel.y[ix]
        active = y >= 0
        complete = conjunction(a, active)
        last = np.r_[panel.episode[ix][1:] != panel.episode[ix][:-1], True]
        require(last.sum() == subset.sum(), "Missing or unsorted clocks")
        output[name] = dict(
            questions=confusion(y[active], a[active]),
            complete=confusion(panel.full[ix], complete),
            last_complete=confusion(panel.full[ix][last], complete[last]),
            last_questions=confusion(y[last][active[last]], a[last][active[last]]),
        )
    return output


def joint(result):
    statuses = [assess(m)["screen"] for m in result]
    return (
        "fail" if "fail" in statuses else ("pass" if all(v == "pass" for v in statuses) else "insufficient")
    )


def cells(panel, answer):
    # Each cell has one task, one requirement, one policy and one appearance.
    # Keep task identity even where two tasks use the same visual output head.
    from samples import HEADS

    counts = Counter()
    tables = {}
    for policy in np.unique(panel.model):
        for suite in np.unique(panel.suite):
            for task, heads in enumerate(HEADS):
                use = (panel.model == policy) & (panel.suite == suite) & (panel.task == task)
                for unit in range(len(heads)):
                    tables_for_cell = []
                    for grid in panel.grid[:2]:
                        ix = grid[use[panel.episode[grid]]]
                        tables_for_cell.append(confusion(panel.y[ix, unit], answer[ix, unit]))
                    key = f"{policy}/{suite}/{task}/{unit}"
                    tables[key] = tables_for_cell
                    counts[joint(tables_for_cell)] += 1
    return dict(counts=dict(counts), tables=tables)


def scheduled(panel, score, question_rule=None, breakdown=True):
    out = {}
    groups = list(panel.groups())
    choices = {"zero": calls(score, (0.0, 0.0))}
    if question_rule is not None:
        choices["selective"] = question_calls(score, panel.heads, question_rule)
    for name, answer in choices.items():
        out[name] = {
            field: correspondence(panel, answer, subset)
            for field, subset in (groups if breakdown else groups[:1])
        }
        if question_rule is not None:
            out[name]["gate"] = cells(panel, answer)
    return out


def clusters(panel, scores):
    """Accumulate vectors over all ten attempts per starting state for offline resampling."""

    def vector(result, group):
        pair = result["pair"]
        exact = (pair == 5) & panel.success & group
        return [
            int(exact.sum()),
            int((exact & ~result["alarm"]).sum()),
            int((result["alarm"] & group).sum()),
            int(((result["final"] == 1) & panel.success & group).sum()),
            int(((result["final"] == 1) & ~panel.success & group).sum()),
        ]

    series = {
        name: histories(panel, calls(level(score, panel.y >= 0), (0.0, 0.0)))
        for name, score in scores.items()
    }
    by_task = []
    for task in range(10):
        blocks = []
        for state in np.unique(panel.start[panel.task == task]):
            group = panel.start == state
            require(group.sum() == 10 and (panel.task[group] == task).all(), "Incomplete cluster")
            blocks.append(
                dict(
                    success=int(panel.success[group].sum()),
                    readers={k: vector(v, group) for k, v in series.items()},
                )
            )
        by_task.append(blocks)
    return by_task


def paired(blocks, comparisons, draws=DRAWS, seed=RESAMPLE_SEED):
    """Differences of paired ratios, with a shared draw for both readers and all events."""
    n = len(blocks[0])
    require(len(blocks) == 10 and n >= 2 and all(len(b) == n for b in blocks), "Unbalanced clusters")
    rng = np.random.default_rng(seed)
    ix = rng.integers(n, size=(draws, 10, n)) + n * np.arange(10)[None, :, None]
    ix = ix.reshape(draws, -1)
    rows = [row for task in blocks for row in task]
    pos = np.array([r["success"] for r in rows])
    den = np.column_stack([pos, pos, np.full_like(pos, 10), pos, 10 - pos])
    denom = den[ix].sum(1)
    result = {}
    for first, reference in comparisons:
        a, b = (np.array([r["readers"][k] for r in rows]) for k in (first, reference))
        difference = a - b
        num = difference[ix].sum(1)
        stats = {}
        for j, field in enumerate(("exact", "first_at_T", "early", "sensitivity", "timeout_fpr")):
            good = denom[:, j] > 0
            series = num[good, j] / denom[good, j]
            pooled = int(den[:, j].sum())
            stats[field] = dict(
                change=int(difference[:, j].sum()),
                support=pooled,
                usable=int(good.sum()),
                ci95=np.quantile(series, [0.025, 0.975]).tolist() if len(series) else None,
            )
        result[f"{first}-{reference}"] = stats
    return result
