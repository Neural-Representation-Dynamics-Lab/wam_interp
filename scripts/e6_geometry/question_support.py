"""Recompute training question support for the PR 56 sampling recipe without loading a model."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cohorts import load, save


def count(manifest):
    from gr3.data import units, to_change

    index = load(manifest / "index.json")
    roots = load(manifest / "roots.json")
    rows = Counter()
    for r in index:
        if r["split"] != "train":
            continue
        path = Path(roots[r["panel"]]) / "runs" / r["case"] / r["archive"]
        with np.load(path, allow_pickle=False) as z:
            questions, y = units(r["task"], load(path.with_suffix(".json"))["predicates"], z["pred"])
            steps = np.unique(np.r_[z["imag_t"][:, 0] + 8, np.arange(len(y) - 5, len(y))])
        for j, question in enumerate(questions):
            hit = y[steps, j].astype(bool)
            near = (~hit) & (to_change(SimpleNamespace(steps=steps, y_all=y), j) <= 5)
            rows[question, "pos"] += int(hit.sum())
            rows[question, "hard"] += int(near.sum())
            rows[question, "easy"] += int((~hit & ~near).sum())
    return {q: {t: rows[q, t] for t in ("pos", "hard", "easy")} for q in sorted({k for k, t in rows})}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    save(args.output, count(args.manifest))
