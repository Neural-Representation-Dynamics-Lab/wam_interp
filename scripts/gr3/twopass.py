"""GR4 two-pass goal labeler, the parts that need no model. Pass 1 reads coarse frames (every STRIDE-th step) and places
one switch (No ... No, Yes ... Yes) on the task margin: rough switch step t1. Pass 2 reads every step of t1 - HALF ..
t1 + HALF (full frame or a crop around the goal objects) and places the switch again: the call. The task is complete
iff every question is Yes, so its margin is the minimum over the questions."""
import numpy as np

from gr3.temporal import one_switch

STRIDE = 8  # pass 1: steps 0, STRIDE, 2 STRIDE, ... and the last step
HALF = 8  # pass 2: steps t1 - HALF .. t1 + HALF
CROP_PX = 512  # pass-2 crops are cut from frames rendered at this size
PAD = 0.25  # of the crop box side, each way
MIN_SIDE = 96  # px at CROP_PX


def coarse(T):
    """Pass-1 steps of a rollout with states 0..T."""
    return np.unique(np.r_[np.arange(0, T + 1, STRIDE), T])


def task_margin(m):
    """m [N, U] question margins -> [N]."""
    return m.min(1)


def switch(steps, m):
    """steps [N] increasing, task margins m [N] -> first step read complete after one-switch decoding (None: never)."""
    on = one_switch(m)
    return int(steps[on][0]) if on.any() else None


def switch_q(steps, m):
    """steps [N], question margins m [N, U] -> the last of the per-question switches (None if any question never
    switches): each question placed on its own, then all must hold."""
    on = [switch(steps, m[:, u]) for u in range(m.shape[1])]
    return None if None in on else max(on)


def window(t1, T):
    return np.arange(max(t1 - HALF, 0), min(t1 + HALF, T) + 1)


def first_true(y):
    """Task truth per step, bool [T + 1] -> first step it holds (the success transition)."""
    on = np.flatnonzero(y)
    if not len(on) or on[0] == 0:
        raise ValueError("no success transition: the task never holds, or holds from the start")
    return int(on[0])


def calls(s, t):
    """True first-success steps s [n] and calls t [n] (None: never called) -> counts."""
    d = np.array([np.inf if c is None else c - x for x, c in zip(s, t)])  # call - truth
    return {"n": len(d), "exact": int((d == 0).sum()), "within_1": int((abs(d) <= 1).sum()),
            "within_2": int((abs(d) <= 2).sum()), "early": int((d < 0).sum()), "late": int((d > 0).sum()),
            "never": int(np.isinf(d).sum())}


def square(rc):
    """Projected points [K, 2] -> (row0, col0, side): the padded square box around them, inside the image."""
    lo, hi = rc.min(0), rc.max(0)
    side = int(min(max((hi - lo).max() * (1 + 2 * PAD), MIN_SIDE), CROP_PX))
    mid = (lo + hi) / 2
    r0, c0 = (int(np.clip(round(m - side / 2), 0, CROP_PX - side)) for m in mid)
    return r0, c0, side
