"""Optional sequential replay of the four-reader generated-video comparison.

Use pinned local snapshots. No results leave this process other than printed
aggregates. The optional training file index stays in the requested cache.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys

import numpy as np

import check_judge_splits as split
import near_goal
from ordinal import expectation
import replay_robojudge as judge
from rewardbench import check


def run_judge(folder, templates, items):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cpu = AutoProcessor.from_pretrained(folder, local_files_only=True)
    cpu.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", use_kernels=False,
    ).eval()
    outputs = []
    for start in range(0, len(items), 16):
        dialogs = [judge.dialog(templates, "IA", ex) for ex in items[start:start+16]]
        values = judge.predict(cpu, model, dialogs, "IA")
        check(all(value is not None for value in values), "Unaligned judge score")
        outputs.extend(values)
        if len(outputs) % 80 == 0:
            print("RoboJudge", len(outputs), file=sys.stderr, flush=True)
    return outputs


def compact(raw):
    check(set(raw) == set(range(len(raw))), "Missing or unordered items")
    return [(raw[i]["score"], expectation(raw[i]["logits5"])) for i in range(len(raw))]


def aggregate(items, readings, excluded):
    out = {}
    for k, values in readings.items():
        check(len(items) == len(values), "Incomplete prediction panel")
        check(all(x is not None and len(x) == 2 and x[0] in range(1, 6) for x in values), "Missing output")
        out[k] = np.asarray(values, dtype=float)
    grades = {name: x[:, 0].astype(int) for name, x in out.items()}
    means = {name: x[:, 1] for name, x in out.items()}
    return near_goal.summarize(items, grades, means, np.asarray(excluded, dtype=bool))


def call_choice(base, adapter, items):
    import replay_choice

    processor, model = replay_choice.choice_reader.load(base, adapter)
    return compact(replay_choice.score_items(processor, model, items))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split.options(parser)
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--inference", type=Path, required=True)
    parser.add_argument("--sft", type=Path)
    parser.add_argument("--reasoning", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows, excluded = split.check_release(args.data, args.metadata, args.index, args.fetch_hashes)
    config = judge.templates(args.inference)
    limit = 800 if args.limit is None else args.limit
    check(1 <= limit <= 800, "Bad sample count")
    movies, _ = judge.prepare(args.data, limit)
    items = [(i, file, task) for i, (file, task) in enumerate(movies)]
    check([r["instruction"] for r in rows[:limit]] == [x[2] for x in items], "Incorrect order")
    truth, masks = near_goal.panels(rows)
    for name, mask in masks.items():
        print(name, int(mask.sum()), "clips,", int(truth[mask].sum()), "full completions", file=sys.stderr)
    if args.check_only:
        return
    check(all([args.judge, args.sft, args.reasoning, args.base, args.adapter]), "Need all four checkpoints")
    os.environ.update(HF_HUB_OFFLINE="1", FORCE_QWENVL_VIDEO_READER="decord",
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", JEVANY_MEDIA="full", JEVANY_MERGE_BF16="1")
    import torch
    from replay_ratings import run

    torch.set_num_threads(5)
    readers = {"ia": run_judge(args.judge, config, movies)}
    for key, name, source in [("rr", "sft", args.sft), ("r1", "reasoning", args.reasoning)]:
        gc.collect()
        torch.cuda.empty_cache()
        readers[key] = compact(run(name, source, items, 10))
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_num_threads(4)
    readers["jv"] = call_choice(args.base, args.adapter, items)
    if args.limit is not None:
        print("Smoke check only", {k: len(v) for k, v in readers.items()})
        return
    report = aggregate(rows, readers, excluded)
    saved = json.loads((Path(__file__).parent/"numbers"/"grade-limits.json").read_bytes())["generated"]
    print("All aggregate fields identical:", report == saved, file=sys.stderr)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
