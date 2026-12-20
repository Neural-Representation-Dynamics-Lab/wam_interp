"""G5: read a whole clip at once. Per unit, the answers over a rollout's frames are forced to one switch (No ... No,
Yes ... Yes), placed where it best fits the per-frame margins (log-odds). Offline: it uses later frames, as a label
for a finished imagined clip can."""
import numpy as np


def one_switch(m):
    """m [N] margins in frame order -> bool [N]: argmax over s of sum log sig(-m[:s]) + sum log sig(m[s:])."""
    neg, pos = -np.logaddexp(0, m), -np.logaddexp(0, -m)  # log sig(-m), log sig(m)  [N]
    score = np.concatenate([[0], np.cumsum(neg)]) + np.concatenate([np.cumsum(pos[::-1])[::-1], [0]])  # [N + 1]
    s = int(np.argmax(score))
    return np.arange(len(m)) >= s


def decode(ex, m):
    """Apply one_switch per (rollout, unit) over frames ordered by step index; returns bool answers aligned to ex."""
    out = np.zeros(len(m), bool)
    for k in np.unique(ex["r"]):
        for u in np.unique(ex["u"][ex["r"] == k]):
            idx = np.flatnonzero((ex["r"] == k) & (ex["u"] == u))
            idx = idx[np.argsort(ex["i"][idx])]
            out[idx] = one_switch(m[idx])
    return out
