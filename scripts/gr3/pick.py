"""Which steps of a rollout to render, and the labelled units the readers are scored on (no simulator needed)."""
import numpy as np

FAR = 60  # render every FAR-th step away from changes
BEFORE, AFTER = 5, 1  # render steps c - BEFORE .. c + AFTER around each conjunct change at step c


def changes(P):
    """P bool [T + 1, P] -> steps c >= 1 where any conjunct differs from step c - 1."""
    return np.flatnonzero((P[1:] != P[:-1]).any(1)) + 1


def steps(P):
    last = len(P) - 1
    near = [np.arange(c - BEFORE, c + AFTER + 1) for c in changes(P)]
    s = np.concatenate([np.arange(0, last + 1, FAR), [last - 1, last], *near])
    return np.unique(np.clip(s, 0, last))


def tail(P, st, every):
    """GR4a: steps st plus every `every`-th step from the first step where every conjunct holds to the end (st if never)."""
    done = np.flatnonzero(P.all(1))
    return st if not len(done) else np.union1d(st, np.arange(done[0], len(P), every))
