"""Recreate intervals from anonymous sums over ten executions per physical start.

No predictions, videos, simulator, model or fitted parameters are needed.
The last picture changes while the prior images are fixed in the boundary test.
"""
from __future__ import annotations

import numpy as np

from audit import check, check_fields, read
from resample import interval


def draws(count, seed):
    """Draw whole matched starts within task. Then draw tasks with replacement."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, count, size=(10000, 10, count))
    if count > 1:
        matrix = (draws[..., None] == np.arange(count)).sum(2).reshape(10000, -1)
        check(np.all(matrix.sum(1) == 10*count), "Wrong paired sample size")
        yield "starts", matrix
    tasks = rng.multinomial(10, [.1]*10, size=10000)
    yield "tasks", np.repeat(tasks, count, axis=1)


def estimates(matrix, rows):
    # Form rates after pooling to preserve the question-weighted estimand.
    n, changes, calls, tp = (matrix @ np.asarray(rows, dtype=float)).T
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "f1": 2*tp/(changes+calls),
            "precision": tp/calls,
            "recall": tp/changes,
            "errors_per_1000": 1000*(changes+calls-2*tp)/n,
        }


def window_intervals(b, tables, old):
    for axis, weights in draws(b["slots"], b["windows_seed"]):
        for view, measurements in b["windows"].items():
            target = tables[view]["boot"][axis[:-1] if old else axis]
            expected = target["level"]["temporal"] if old else target["estimate"]
            all_results = {k: estimates(weights, m) for k, m in measurements.items()}
            first = all_results.pop("temporal")
            for field, rates in first.items():
                check_fields(expected[field], interval(rates))
                for other, result in all_results.items():
                    if other == "persistence" and field == "precision":
                        continue
                    want = target["changes"][other][field]
                    check_fields(want, interval(rates-result[field]))


def boundary_intervals(b, target):
    for axis, w in draws(b["slots"], b["boundary_seed"]):
        table = {k: np.asarray(v, dtype=float) for k, v in b["boundary"].items()}
        chosen = table.pop("temporal")
        for other, compare in table.items():
            check(np.array_equal(chosen[:, 0], compare[:, 0]), "Different eligible pairs")
            change = w @ (chosen-compare)
            for i, group in enumerate(("success", "timeout"), 1):
                counts = chosen[:, 0] if i == 1 else 10-chosen[:, 0]
                with np.errstate(invalid="ignore", divide="ignore"):
                    delta = 100*change[:, i]/(w @ counts)
                check_fields(target[group][other][axis], interval(delta))


def camera_intervals(x):
    """Reconstruct per-100 changes relative to front only for the same starts."""
    table = x["results"]
    base = np.array(table["front"]["blocks"], dtype=int)
    for axis, w in draws(x["slots"], 18122026):
        n, successes = (w @ base[:, :2]).T
        for key, target in x["comparisons_to_front"].items():
            delta = w @ (np.array(table[key]["blocks"], dtype=int) - base)
            for j, field in enumerate(x["block_fields"][2:], 2):
                size = {"exact": successes, "timeout": n - successes}.get(field, n)
                with np.errstate(invalid="ignore", divide="ignore"):
                    changes = 100*delta[:, j]/size
                check_fields(target[field][axis], interval(changes))
    print("Replayed matched camera contrasts")


def transfer_intervals(x):
    """Redo the two paired bootstraps from the held-task confusion counts."""
    from rating_transfer import summarize

    estimates = summarize(x["groups"])
    check(estimates.keys() == x["results"].keys(), "Held-task decision set")
    for key, result in estimates.items():
        reference = x["results"][key]
        check(result["counts"] == reference["counts"], "Held-task totals")
        for scope in ("starts", "tasks"):
            for metric, fields in result[scope].items():
                check_fields(reference[scope][metric], fields, f"{key}/{scope}/{metric}")
    print("Replayed held-task rating intervals on 60 starts and ten tasks")


def replay(tag):
    x = read(tag)
    old = tag == "fixed-prefix"
    rates = read("relative-reader")["summary"]["new"] if old else x["windows"]
    window_intervals(x["blocks"], rates["views"], old)
    boundary_intervals(x["blocks"], x["terminal"]["versus"])
    print(f"Replayed change and boundary intervals for {x['sample']['starts']} physical starts")


if __name__ == "__main__":
    replay("fixed-prefix")
    replay("reserved")
    camera_intervals(read("cameras"))
    transfer_intervals(read("rating-transfer")["executions"])
