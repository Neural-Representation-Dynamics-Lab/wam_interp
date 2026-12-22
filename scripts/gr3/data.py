"""Rendered rollouts (gr3/frames.py output) as goal-reader examples.

A unit is one goal question of a task (corr2.vlm.QUESTIONS; task 8's two moka conjuncts form "Are both moka pots on the
stove?"); its truth is the AND of its conjuncts. Split by physical start: initial states TEST_STATES of every task are
held out, so no test start is ever seen in training, under any policy, seed or arm.
"""
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from corr2.vlm import MOKAS, QUESTIONS, canon

TEST_STATES = (3, 4)
NEAR = (1, 5)  # hard negatives: frames 1-5 steps before the unit turns true


def question(task, conj):
    q = QUESTIONS[(task, canon(conj))]
    return "Are both moka pots on the stove?" if q is MOKAS else q[0]


@dataclass
class Rollout:
    name: str
    task: int
    state: int
    policy: str
    jpg: np.ndarray  # [N] JPEG bytes
    steps: np.ndarray  # [N]
    questions: list  # [U]
    y: np.ndarray  # bool [N, U]
    y_all: np.ndarray  # bool [T + 1, U]

    @property
    def split(self):
        return "test" if self.state in TEST_STATES else "train"

    @property
    def success(self):
        return bool(self.y_all[-1].all())

    def image(self, i):
        return Image.open(io.BytesIO(self.jpg[i])).convert("RGB")


def units(task, predicates, P):
    """P bool [..., P] -> (questions [U], bool [..., U])."""
    cols = {}
    for p, conj in enumerate(predicates):
        cols.setdefault(question(task, conj), []).append(p)
    return list(cols), np.stack([P[..., c].all(-1) for c in cols.values()], -1)


def load(path):
    z = np.load(path, allow_pickle=True)
    task, preds = int(z["task"]), [str(p) for p in z["predicates"]]
    qs, y = units(task, preds, z["pred"])
    _, y_all = units(task, preds, z["pred_all"])
    return Rollout(Path(path).stem, task, int(z["state"]), str(z["policy"]), z["jpg"], z["steps"], qs, y, y_all)


def load_dir(d):
    return [load(f) for f in sorted(Path(d).glob("*.npz"))]


def to_change(r, u):
    """[N] steps from each rendered frame to the next step where unit u turns true (inf if none)."""
    on = np.flatnonzero(~r.y_all[:-1, u] & r.y_all[1:, u]) + 1  # rising edges
    out = np.full(len(r.steps), np.inf)
    for i, s in enumerate(r.steps):
        nxt = on[on > s]
        if len(nxt):
            out[i] = nxt[0] - s
    return out


def examples(rs):
    """All (rollout, frame, unit) triples with label and hard-negative flag, as parallel arrays."""
    R, I, U, Y, H = [], [], [], [], []
    for k, r in enumerate(rs):
        for u in range(len(r.questions)):
            d = to_change(r, u)
            n = len(r.steps)
            R += [k] * n
            I += list(range(n))
            U += [u] * n
            Y += list(r.y[:, u])
            H += list(~r.y[:, u] & (d >= NEAR[0]) & (d <= NEAR[1]))
    return {k: np.array(v) for k, v in zip("riuyh", (R, I, U, Y, H))}


def transitions(rs):
    """Successful rollouts (goal holds at the last step): (rollout index, frame index of the first step with every
    question true, of the step before). A few saved rollouts run on after that step; the first success is the
    transition either way. A rollout that reaches the goal and then loses it is not a success here."""
    out = []
    for k, r in enumerate(rs):
        if not r.success:
            continue
        first = int(np.flatnonzero(r.y_all.all(1))[0])
        pos = {int(s): i for i, s in enumerate(r.steps)}
        if first == 0 or first not in pos or first - 1 not in pos:
            raise ValueError(f"{r.name}: the first success step {first} or the step before was not rendered")
        out.append((k, pos[first], pos[first - 1]))
    return out
