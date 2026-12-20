"""Compare image-only API outputs with the archived batched predictions.

Use the first scheduled +8 call in each stream, one start per task, policy
and suite. No optimization or model selection is done here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cohorts import digest, load, require, save
from decision import calls, conjunction, level, question_calls
from freeze import extract
from predict import GoalReader
from predict_qwen import HardQReader
from samples import HEADS, STREAMS, samples

NAMES = {-1: "defer", 0: "no", 1: "yes"}


def reference(task, score, lock, name):
    heads = HEADS[task]
    values = score[None, : len(heads)]
    active = np.ones_like(values, dtype=bool)
    limits = lock["questions"][name]
    units = question_calls(values, np.asarray([heads]), limits)
    total = level(values, active)
    return {
        "question_ids": list(heads),
        "raw_completion": NAMES[int(calls(total, [0.0, 0.0])[0])],
        "scheduled_screen": NAMES[int(conjunction(units, active)[0])],
        "scheduled_requirements": [NAMES[int(x)] for x in units[active]],
        "transition_screen": NAMES[int(calls(total, lock["calibration"][name]["reject"])[0])],
        "validated_imagined_label": False,
    }


def check(reader, panel, data, scores, lock, name):
    result = {}
    for s, grid in enumerate(panel.grid):
        rows = grid[(panel.key[grid, 4] == 0) & (panel.slot[panel.episode[grid]] == 0)]
        require(len(rows) == 100 and len(np.unique(panel.episode[rows])) == 100, "Wrong serving sample")
        errs = []
        unit = raw = transition = scheduled = 0
        for i in rows:
            t = int(panel.key[i, 1])
            x = data.pixels[i]
            prediction = reader.read(t, x[1]) if name == "hardq" else reader.read(t, *x)
            expected = reference(t, scores[i], lock, name)
            require(
                prediction["question_ids"] == expected["question_ids"]
                and prediction["validated_imagined_label"] is False,
                "Wrong API",
            )
            margins = np.asarray(prediction["raw_margins"])
            ref = scores[i, : len(HEADS[t])]
            require(margins.shape == ref.shape and np.isfinite(margins).all(), "Bad margin")
            errs.extend(np.abs(margins - ref))
            unit += sum(
                a != b
                for a, b in zip(
                    prediction["scheduled_requirements"], expected["scheduled_requirements"], strict=True
                )
            )
            raw += int(prediction["raw_completion"] != expected["raw_completion"])
            transition += int(prediction["transition_screen"] != expected["transition_screen"])
            scheduled += int(prediction["scheduled_screen"] != expected["scheduled_screen"])
        result[STREAMS[s]] = dict(
            inputs=len(rows),
            units=len(errs),
            max_abs=float(np.max(errs)),
            mean_abs=float(np.mean(errs)),
            unit_call_differences=unit,
            raw_goal_differences=raw,
            transition_differences=transition,
            scheduled_goal_differences=scheduled,
        )
    return result


def main(args):
    require(digest(args.lock) == args.commitment, "Wrong reader lock")
    torch.set_num_threads(3)
    lock = load(args.lock)
    panel, scores, _, _, _ = extract(args, args.split, lock)
    data = samples(args.manifest, args.geometry, args.split, streams=STREAMS)
    require(panel.digest == data.digest, "Wrong samples")
    values = {}
    for device in ("cpu", "cuda"):
        reader = GoalReader(args.models, args.lock, args.commitment, device)
        values[device] = check(reader, panel, data, scores["combined"], lock, "combined")
        print(device, values[device], flush=True)
        del reader
    reader = HardQReader(args.models, args.base, args.lock, args.commitment)
    values["hardq"] = check(reader, panel, data, scores["hardq"], lock, "hardq")
    print("hardq", values["hardq"], flush=True)
    save(args.out, dict(panel=panel.digest, split=panel.split, results=values, commitment=args.commitment))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "scores", "models", "hardq", "base", "lock", "geometry", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--split", choices=("test", "prospective"), required=True)
    cli.add_argument("--commitment", required=True)
    main(cli.parse_args())
