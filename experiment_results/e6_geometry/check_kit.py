"""Reconcile a private blind-panel run with the original batched zero-cutoff calls.

This packaging diagnostic is separate from training, model selection and the locked study.
Only counts leave this script. Never commit the input files.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "e6_geometry"))

from blind_panel import read_predictions
from cohorts import digest, load, require, save

HERE = Path(__file__).resolve().parent


def cross(first, second):
    a, b = np.asarray(first, dtype=int), np.asarray(second, dtype=int)
    require(a.shape == b.shape and a.ndim == 1, "Decision shapes")
    return np.bincount(2 * a + b, minlength=4).reshape(2, 2).tolist()


def compare(original, portable, truth):
    """Arrays are episode x time-to-ending (0 through 4) x active requirements."""
    mask = truth >= 0
    require(original.shape == portable.shape == truth.shape and truth.shape[1:] == (5, 2), "Clock shape")
    first = np.all(original | ~mask, axis=2)
    second = np.all(portable | ~mask, axis=2)
    success = np.all((truth == 1) | ~mask, axis=2)
    require(not success[:, 1:].any(), "Earlier completion")
    yes = success[:, 0]
    return {
        "questions": cross(original[mask], portable[mask]),
        "calls": cross(first.ravel(), second.ravel()),
        "exact": cross(first[yes, 0] & ~first[yes, 1], second[yes, 0] & ~second[yes, 1]),
        "positive_at_timeout": cross(first[~yes, 0], second[~yes, 0]),
    }


def original_scores(split, summary, lock, scores, models, *, include_members=False):
    folder = scores / split
    path = folder / "receipt.json"
    require(digest(path) == summary["receipt"], "Original receipt mismatch")
    receipt = load(path)
    require(receipt["panel"] == summary["panel"] and receipt["split"] == split, "Wrong clock")
    if split == "dev":
        # Development predictions were themselves an input to the reader lock.
        require(receipt["commitment"] is None and summary["receipt"] == lock["dev_receipt"], "Dev receipt")
    else:
        require(receipt["commitment"] == summary["commitment"], "Wrong reader lock")
    qwen = models / "hardq0" / (split + ".npz")
    require(digest(qwen) == summary["hardq_scores"], "Wrong original Qwen decisions")
    with np.load(qwen, allow_pickle=False) as data:
        key, truth, hardq = data["key"], data["truth"], data["score"]
        require(str(data["inputs"]) == summary["panel"], "Wrong question inputs")
    arms = {}
    requested = [*lock["combine"], "rgb"] if include_members else lock["combine"]
    for arm in requested:
        members = sorted(name for name in lock["models"] if name.startswith("matched/" + arm + "-"))
        require(len(members) == 3, "Expected three members per arm")
        margins = []
        for name in members:
            f = folder / (name + ".npz")
            require(digest(f) == receipt["scores"][name]["predictions"], "Wrong original scores")
            with np.load(f, allow_pickle=False) as data:
                require(str(data["inputs"]) == summary["panel"], "Wrong CNN inputs")
                require(np.array_equal(data["key"], key) and np.array_equal(data["truth"], truth), "Order")
                margins.append(data["score"])
        arms[arm] = np.mean(margins, axis=0)
    combined = np.mean([arms[name] for name in lock["combine"]], axis=0)
    result = {"hardq": hardq, "combined": combined}
    if include_members:
        result.update(arms)
    return key, truth, result


def main(args):
    published = HERE / "numbers"
    commitment = digest(published / "lock.json")
    lock = load(published / "lock.json")
    meta = load(args.blind / "private-key.json")
    require(meta["lock"] == commitment, "Unknown kit")
    zipfile = args.blind / "queries.zip"
    with zipfile.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == meta["archive"], "Query archive")
    lookup = meta["lookup"]
    predictions = {
        name: read_predictions(args.blind / (name + ".jsonl"), lookup)
        for name in ("hardq", "combined", "cpu")
    }
    seen = set()
    result = {}
    for split in ("test", "prospective"):
        summary = load(published / split / "summary.json")
        key, truth, refs = original_scores(split, summary, lock, args.scores, args.models)
        refs["cpu"] = refs["combined"]
        cases = sorted(np.unique(key[:, 0]).tolist())
        require(len(cases) == summary["attempts"], "Wrong episode count")
        names = {(c, t): tag for tag, (c, _, t, s, *_) in lookup.items() if s == split}
        indices = {
            (int(row[0]), int(row[5])): i for i, row in enumerate(key) if row[3] == 0 and row[5] >= 0
        }
        require(names.keys() == indices.keys() and len(names) == len(cases) * 5, "Incomplete alignment")
        ix = np.array([[indices[c, t] for t in range(5)] for c in cases])
        answers = {name: np.zeros(truth[ix].shape, bool) for name in predictions}
        for i, case in enumerate(cases):
            for t in range(5):
                tag = names[case, t]
                row = ix[i, t]
                _, task, _, _, _, _, y = lookup[tag]
                require(key[row, 1] == task and truth[row][truth[row] >= 0].tolist() == y, "Wrong frame")
                require(tag not in seen, "Repeated query")
                seen.add(tag)
                for name in predictions:
                    answers[name][i, t, : len(y)] = predictions[name][tag]
        result[split] = {name: compare(ref[ix] > 0, answers[name], truth[ix]) for name, ref in refs.items()}
    require(seen == set(lookup) and len(seen) == 2500, "Unscored requests")
    save(args.out, {"commitment": commitment, "original_rows_kit_columns": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("blind", "scores", "models", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    main(parser.parse_args())
