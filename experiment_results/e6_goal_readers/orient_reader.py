"""Apply a single orientation chosen by the distance to task-specific opening images."""
from __future__ import annotations

import numpy as np

VIEWS = ("identity", "left_right", "up_down", "both")


def orient(x, mode):
    if x.shape[-3:] != (128, 128, 3) or mode not in VIEWS:
        raise ValueError("Unexpected image shape or transform")
    if mode in ("left_right", "both"):
        x = x[..., ::-1, :]
    if mode in ("up_down", "both"):
        x = x[..., ::-1, :, :]
    return x


def choose(first, label, references):
    """Receive only first frames, task numbers and median reference photos."""
    tasks = {}
    for k in sorted(set(label)):
        p = first[label == k]
        r = references[k]
        losses = np.stack([np.abs(orient(p, mode) - r).mean(axis=(1, 2, 3))
                           for mode in VIEWS], axis=1)
        tasks[str(k)] = dict(n=len(p), mean=losses.mean(axis=0).tolist(),
                             wins=np.bincount(losses.argmin(axis=1), minlength=4).tolist())
    avg = np.mean([t["mean"] for t in tasks.values()], axis=0)
    return dict(selected=VIEWS[int(avg.argmin())], average=avg.tolist(), tasks=tasks)
