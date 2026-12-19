"""Replay the matched 33-image, five-option test on the public panels.

Set PYTHONPATH to the pinned JevAny checkout. Inference requires local weights.
A partial run prints counts only. No decisions or response texts are written.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

import numpy as np

import choice_reader
import choice_scores
from replay_ratings import datasets, run
from rewardbench import check, sample


def score_items(processor, model, items):
    answers = {}
    for key, path, task in items:
        frames = sample(path)
        encoded = choice_reader.encode(processor, frames, task)
        values = choice_reader.predict(model, encoded)
        answers[key] = dict(logits5=values, score=int(np.argmax(values)) + 1)
        if len(answers) % 40 == 0:
            print(len(answers), "/", len(items), file=sys.stderr, flush=True)
    check(len(answers) == len(items), "Repeated questions")
    return answers


def compare(dataset, rows, pointer, reasoning):
    check(set(pointer) == set(reasoning) == {r["id"] for r in rows}, "Incomplete answers")
    current = [pointer[r["id"]] for r in rows]
    previous = [reasoning[r["id"]] for r in rows]
    if dataset == "reward":
        return choice_scores.ordinal(rows, current, previous)
    labels = np.asarray([r["reference"] for r in rows])
    check(set(labels) == {0, 1}, "Expected both classes")
    binary = choice_scores.predictions(current, previous)[1]
    result = {}
    for k, answer in binary.items():
        matrix = np.bincount(labels * 3 + answer + 1, minlength=6).reshape(2, 3)
        tn, tp = matrix[0, 1], matrix[1, 2]
        result[k] = dict(table=matrix.tolist(), strict_ba=float(
            .5 * (tn / matrix[0].sum() + tp / matrix[1].sum())))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("reward", "generated", "world"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--reasoning", type=Path)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    with ExitStack() as stack:
        rows, items = datasets(args.dataset, args.data, stack)
        if args.limit is not None:
            check(0 < args.limit <= len(items), "Invalid limit")
            items = items[:args.limit]
        if args.check_only:
            first = sample(items[0][1])
            check(first.shape == (33, 512, 512, 3), "Unexpected frames")
            print(len(rows), "rows,", len(items), "questions, first clip", first.shape)
            return
        if not args.adapter or not args.base or not (args.limit or args.reasoning):
            p.error("Pass --adapter and --base. Full comparisons also require --reasoning.")
        os.environ.update(TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", JEVANY_MEDIA="full",
                          JEVANY_MERGE_BF16="1", HF_HUB_OFFLINE="1")
        import torch

        torch.set_num_threads(4)
        reference = run("reasoning", args.reasoning, items, 10) if args.reasoning else None
        processor, model = choice_reader.load(args.base, args.adapter)
        outputs = score_items(processor, model, items)
        if args.limit is not None:
            print("Smoke test only,", len(outputs), "five-option answers")
            return
        result = compare(args.dataset, rows, outputs, reference)
        print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
