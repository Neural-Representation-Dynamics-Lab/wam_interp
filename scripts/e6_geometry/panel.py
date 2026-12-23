"""Alignment, presentation metadata and sampling support for frozen scores."""

from __future__ import annotations

import hashlib
import numpy as np

from cohorts import digest, load, require, verify
from samples import HEADS


class Panel:
    def __init__(self, index, split, key, y):
        self.split = split
        self.key = key
        self.y = y
        require(
            key.ndim == 2
            and key.shape[1] == 6
            and y.shape == (len(key), 2)
            and np.isin(y, (-1, 0, 1)).all(),
            "Unexpected data shape or label",
        )
        cases, self.episode = np.unique(key[:, 0], return_inverse=True)
        require(
            cases.tolist() == [i for i, r in enumerate(index) if r["split"] == split],
            "Wrong cases or order",
        )
        rows = [index[i] for i in cases]
        self.ids = cases
        for field in ("model", "task", "suite", "setting", "start", "slot"):
            setattr(self, field, np.asarray([r[field] for r in rows]))
        require(np.array_equal(self.task[self.episode], key[:, 1]), "Wrong task")
        lookup = np.asarray([(*q, 0) if len(q) == 1 else q for q in HEADS])
        self.heads = lookup[key[:, 1]]
        require(np.array_equal(y[:, 1] < 0, key[:, 1] == 5) and (y[:, 0] >= 0).all(), "Absent question")
        self.full = (y != 0).all(1)
        self.real = key[:, 3] == 0
        require(
            np.isin(key[:, 3], (0, 1, 2)).all() and np.isin(key[:, 5], range(-1, 5)).all(),
            "Unknown stream or ending offset",
        )
        require(len(np.unique(key[:, (0, 2, 3)], axis=0)) == len(key), "Duplicated execution clock")
        tail = [np.flatnonzero(key[:, 5] == d) for d in range(5)]
        self.end, self.before = tail[:2]
        for d, ix in enumerate(tail):
            require(
                np.array_equal(key[ix, 0], cases)
                and self.real[ix].all()
                and np.array_equal(key[ix, 2] + d, key[self.end, 2]),
                "Tail is not adjacent",
            )
        self.success = self.full[self.end]
        self.early = self.real & (key[:, 5] != 0)
        require(
            not self.full[self.early].any()
            and (key[self.early, 2] < key[self.end, 2][self.episode[self.early]]).all(),
            "State observed after an ending",
        )
        self.grid = [np.flatnonzero((key[:, 3] == s) & (key[:, 4] >= 0)) for s in range(3)]
        clock = self.grid[0]
        same = np.diff(key[clock, 0]) == 0
        require(
            (np.diff(key[clock, 0]) >= 0).all()
            and (np.diff(key[clock, 2])[same] > 0).all()
            and (np.diff(key[clock, 4])[same] == 1).all()
            and (key[clock[np.r_[True, ~same]], 4] == 0).all(),
            "Nonconsecutive chunks",
        )
        require(np.all(np.bincount(self.episode[clock], minlength=len(cases)) > 0), "Missing rollout")
        for ix in self.grid[1:]:
            require(
                np.array_equal(key[clock][:, [0, 1, 2, 4]], key[ix][:, [0, 1, 2, 4]])
                and np.array_equal(y[clock], y[ix]),
                "Misaligned forecast or comparison truth",
            )
        require(((key[:, 5] >= 0) | (key[:, 4] >= 0)).all(), "Unclassified observation")
        self.digest = hashlib.sha256(key.tobytes() + y.tobytes()).hexdigest()

    def groups(self):
        yield "all", np.ones(len(self.ids), bool)
        for field in ("model", "suite", "task", "setting"):
            a = getattr(self, field)
            for value in np.unique(a):
                yield f"{field}/{value}", a == value
        for name in np.unique(self.model):
            for env in np.unique(self.suite):
                yield f"{name}/{env}", (self.model == name) & (self.suite == env)


def scores_from(path, manifest, split, panel=None):
    with np.load(path, allow_pickle=False) as z:
        if panel is None:
            index = load(manifest / "index.json")
            verify(index)
            require(
                digest(manifest / "index.json") == load(manifest / "support.json")["index"],
                "Assignment hash mismatch",
            )
            panel = Panel(index, split, z["key"], z["truth"])
        require(
            split == panel.split
            and str(z["inputs"]) == panel.digest
            and np.array_equal(panel.key, z["key"])
            and np.array_equal(panel.y, z["truth"]),
            f"Misaligned reader at {path.name}",
        )
        scores = z["score"].astype(float)
        require(scores.shape == panel.y.shape and np.isfinite(scores).all(), "Invalid margins")
    return panel, scores
