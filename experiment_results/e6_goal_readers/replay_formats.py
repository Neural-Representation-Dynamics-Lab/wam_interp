"""Recompute all crossed input comparisons for RoboRewardBench.

Use --check-only for a CPU audit and --limit for a GPU smoke test. Neither
produces a benchmark result. No media, predictions or model text are saved.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import factor_video as media
from factor_stats import ARMS, NETS, grade_report
from r1_video import check, digest, load
from rewardbench import from_tree, questions


def prepare(question, clips, shape):
    pixels = media.movie(clips[question["video"]], shape)
    instruction = question["task"]
    code = digest(digest(memoryview(pixels)).encode() + instruction.encode())
    return pixels, instruction, code


def predict(processor, model, items, options):
    """Reduce the batch only on a GPU memory error, preserving input order."""
    import torch

    try:
        return media.score(processor, model, items, **options)
    except torch.cuda.OutOfMemoryError:
        if len(items) <= 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(items) // 2
    print("Halving batch of", len(items), file=sys.stderr, flush=True)
    return (predict(processor, model, items[:mid], options)
            + predict(processor, model, items[mid:], options))


def run(samples, clips, shape, batch, engine=None):
    values, identities = {}, []
    strict = 0
    with ThreadPoolExecutor(3) as pool:
        for offset in range(0, len(samples), batch):
            group = samples[offset:offset+batch]
            videos = list(pool.map(lambda row: prepare(row, clips, shape), group))
            identities.extend(v[2] for v in videos)
            if engine is None:
                continue
            proc, net, options = engine
            preds = predict(proc, net, [(x, s) for x, s, _ in videos], options)
            for q, out in zip(group, preds, strict=True):
                values[q["id"]] = out["score"] or 0
                strict += int(out["strict"])
            if offset == 0 or len(values) % 240 == 0 or len(values) == len(samples):
                print(shape, len(values), "/", len(samples), file=sys.stderr, flush=True)
    code = digest(json.dumps(identities, separators=(",", ":")).encode())
    counts = Counter(values.values())
    return values, dict(pixels=code, histogram=[counts[i] for i in range(6)], strict=strict)


def evaluate(method, folder, samples, clips, stored, limited):
    proc, net = load(folder)
    engine = (proc, net, media.setup(method, folder/"README.md"))
    predictions = {}
    for shape in ARMS:
        ref = stored[method][shape]
        batch = 10 if shape == "33x512" else 24
        check(ref["batch"] == batch, "Original batch differs")
        output, info = run(samples, clips, shape, batch, engine)
        predictions[shape] = output
        if limited:
            print(method, shape, "smoke test", len(output))
            continue
        check(info["pixels"] == ref["pixels"], "RGB or instructions changed")
        comparisons = {k: info[k] == ref[k] for k in ("histogram", "strict")}
        if batch == 24:
            repeated, rep = run(samples[:120], clips, shape, 10, engine)
            info["changed"] = sum(repeated[k] != output[k] for k in repeated)
            comparisons["repeat"] = info["changed"] == ref["batch_check"]["changed"]
            comparisons["repeat_counts"] = rep["histogram"] == ref["batch_check"]["histogram"]
        print(method, shape, info, "matches", comparisons, file=sys.stderr)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--sft", type=Path)
    parser.add_argument("--reasoning", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    rows, clips = from_tree(args.data)
    samples = questions(rows)
    saved = json.loads((Path(__file__).resolve().parent/"numbers"/"video-formats.json").read_bytes())
    original = saved["official"]["profiles"]
    if args.limit is not None:
        check(0 < args.limit <= len(samples), "Invalid smoke test size")
        samples = samples[:args.limit]
    if args.check_only:
        for shape in ARMS:
            _, info = run(samples, clips, shape, 24)
            if args.limit is None:
                for net in NETS:
                    check(info["pixels"] == original[net][shape]["pixels"], "Media hash differs")
            print(len(samples), shape, info["pixels"])
        return

    import torch

    torch.set_num_threads(5)
    check(args.sft and args.reasoning, "Please supply both model directories")
    grades = {}
    for method, folder in zip(NETS, (args.sft, args.reasoning), strict=True):
        grades[method] = evaluate(method, folder, samples, clips, original, args.limit is not None)
        gc.collect()
        torch.cuda.empty_cache()
    if args.limit is None:
        report = grade_report(rows, grades)
        print("Matches published aggregates:", report == saved["official"]["results"], file=sys.stderr)
        print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
