"""Support and stability by visual requirement, with execution as the reference."""

from __future__ import annotations

import numpy as np

from decision import calls, confusion, question_calls


def questions(panel, start, scores, bounds):
    """Pool matching prompts only. Never select a prompt on the prospective panel."""
    base = panel.grid[0]
    y = panel.y[base]
    heads = panel.heads[base]
    source_start = panel.start[panel.episode[base]]
    result = {}
    for mode in ("zero", "selective"):
        answers = {}
        for name, ix in zip(("real", "reconstruction", "forecast"), panel.grid, strict=True):
            answers[name] = (
                calls(scores[ix], (0, 0)) if mode == "zero" else question_calls(scores[ix], heads, bounds)
            )
        rows = {}
        for h in range(17):
            use = (heads == h) & (y >= 0)
            changed = use & (y != start)
            table = {}
            for key, subset in (("all", use), ("changed", changed)):
                table[key] = dict(
                    starts=int(len(np.unique(source_start[subset.any(1)]))),
                    **{name: confusion(y[subset], values[subset]) for name, values in answers.items()},
                )
            rows[str(h)] = table
        result[mode] = rows
    return result
