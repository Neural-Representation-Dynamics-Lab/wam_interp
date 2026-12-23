"""Replay the paired interval for the primary reduction in control errors.

NumPy is optional for the other checks. Each row pools both streams and all
ten exposures of one starting state. No image or episode file is used.
"""
from __future__ import annotations

import numpy as np

from audit import check, check_fields, read


def interval(values):
    keep = values[np.isfinite(values)]
    return {
        "valid": len(keep),
        "ci95": np.quantile(keep, [.025, .975]).tolist() if len(keep) >= 9500 else None,
    }


def check_distribution(w, m, target, prefix):
    """Compute paired differences after resampling whole physical starts."""
    _, _, pos, neg, missed = m.T
    gain = pos - neg
    denom = m[:, 0]
    change = 100 * (w @ gain) / (w @ denom)
    uniform = 100 * (w @ (gain / denom)) / w.sum(1)
    check_fields(target[prefix], interval(change))
    check_fields(target["equal_start_" + prefix], interval(uniform))
    if prefix == "stratified":
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = (w @ (pos + missed)) / (w @ (neg + missed))
        check_fields(target["ratio_interval"], interval(factor))
    return interval(change)["ci95"]


def main():
    x = read("strata")
    reference = read("prospective")["paired"]["control"]["vote"]["both"]
    strata = np.asarray(x["counts"], dtype=np.float64)
    rng = np.random.default_rng(x["seed"])
    tasks, width = x["tasks"], x["starts_per_task"]
    n = tasks * width
    draw = rng.integers(0, width, size=(10000, tasks, width))
    offsets = width * np.arange(tasks)[None, :, None]
    ids = (draw + offsets).reshape(-1, n)
    # Each repeat draws six starts from each of the ten tasks.
    bag = np.arange(10000)[:, None] * n + ids
    w = np.bincount(bag.ravel(), minlength=10000 * n).reshape(10000, n)
    check(np.all(w.reshape(10000, tasks, width).sum(2) == width), "Stratum size error")
    primary = check_distribution(w, strata, reference, "stratified")
    tasks_draw = rng.multinomial(tasks, [1 / tasks] * tasks, size=10000)
    sensitivity = check_distribution(np.repeat(tasks_draw, width, axis=1), strata, reference, "task_bootstrap")
    print(f"Accuracy difference in percentage points, 95% interval across starts {primary}")
    print(f"Resampling whole tasks instead gives {sensitivity}")


if __name__ == "__main__":
    from verify_history import verify_history
    from verify_stopping import verify_stopping
    from verify_supervisor import verify_supervisor
    from verify_clock import verify_clock
    from verify_groups import verify_groups
    main()
    verify_groups(replay=True)
    verify_clock(replay=True)
    verify_supervisor(replay=True)
    verify_stopping(replay=True)
    verify_history(replay=True)
