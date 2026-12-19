"""Optional matched video rerun. Provide local snapshots of both 8B models.

No output files are written. A short run exercises the path but has no metrics.
A full reward run prints all benchmark metrics, with no individual records.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import tarfile
import tempfile
from contextlib import ExitStack
from pathlib import Path

import rewardbench
from r1_video import (
    answer, check, digest, load, score, supervised_answer, supervised_template, task_template,
)

GOALS = {
    2: "turn on the stove and put the moka pot on it",
    3: "put the black bowl in the bottom drawer of the cabinet and close it",
    5: "pick up the book and place it in the back compartment of the caddy",
    8: "put both moka pots on the stove",
    9: "put the yellow and white mug in the microwave and close it",
}


def datasets(key, path, stack):
    if key == "reward":
        rows, clips = rewardbench.from_tree(path)
        items = [(q["id"], clips[q["video"]], q["task"]) for q in rewardbench.questions(rows)]
    elif key == "generated":
        from replay_robojudge import manifest, prepare

        entries = manifest(path)
        videos, _ = prepare(path, 800)
        items = [(j, file, instruction) for j, (file, instruction) in enumerate(videos)]
        rows = [dict(id=j, reference=int(meta["goal_completed"] == 2)) for j, meta in enumerate(entries)]
    else:
        import world_data

        images, meta = world_data.records(path)
        del images
        dest = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        by_input = {}
        rows = []
        for r in meta:
            code = r["video"]
            check(by_input.setdefault(code, GOALS[r["task"]]) == GOALS[r["task"]], "Task changed")
            rows.append(dict(id=code, reference=r["label"]))
        check(len(by_input) == 1103 and len(rows) == 1200, "Incomplete boundary set")
        with tarfile.open(path, "r|gz") as archive:
            for file in archive:
                if not file.isfile() or not file.name.startswith(world_data.START):
                    continue
                if file.name.endswith("/rollout.mp4"):
                    check(0 < file.size < 32000000, "Unexpected rollout size")
                    raw = archive.extractfile(file).read()
                    name = digest(raw)
                    check(name in by_input, "Unexpected video")
                    (dest / (name+".mp4")).write_bytes(raw)
        items = [(k, dest/(k+".mp4"), by_input[k]) for k in sorted(by_input)]
    check(len(items) == len(set(k for k, _, _ in items)), "Repeated query")
    return rows, items


def run(name, directory, items, batch):
    import torch

    processor, model = load(directory)
    card = directory / "README.md"
    sft = name == "sft"
    template = supervised_template(card) if sft else task_template(card)
    results = {}
    for start in range(0, len(items), batch):
        subset = items[start:start+batch]
        clips = [(rewardbench.sample(path), text) for _, path, text in subset]
        outputs = score(processor, model, clips, template, parser=supervised_answer if sft else answer,
                        cap=64 if sft else 2048)
        for (key, _, _), value in zip(subset, outputs, strict=True):
            results[key] = value
        if start == 0 or len(results) % 40 == 0 or len(results) == len(items):
            print(name, len(results), "/", len(items), file=sys.stderr, flush=True)
    del processor, model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def binary(rows, outputs):
    """All rows count. An unparsed answer can never be correct."""
    table = [[0, 0, 0], [0, 0, 0]]
    for r in rows:
        grade = outputs[r["id"]]["score"]
        col = 0 if grade is None else (2 if grade == 5 else 1)
        table[r["reference"]][col] += 1
    return {"table": table, "balanced_accuracy": .5*sum(row[i+1]/sum(row) for i, row in enumerate(table))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["generated", "reward", "world"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--sft", type=Path)
    parser.add_argument("--reasoning", type=Path)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    check(0 < args.batch <= 64, "Unexpected batch size")
    with ExitStack() as stack:
        rows, items = datasets(args.dataset, args.data, stack)
        if args.limit is not None:
            check(0 < args.limit <= len(items), "Invalid subset size")
            items = items[:args.limit]
        if args.check_only:
            frame_grid = rewardbench.sample(items[0][1]).shape
            check(frame_grid == (33, 512, 512, 3), "Incorrect video sampling")
            print(len(rows), "rows,", len(items), "queries, sample shape", frame_grid)
            return

        check(args.dataset != 'reward' or args.limit or (args.sft and args.reasoning),
              'Both checkpoints are required for the full paired report')
        import torch

        torch.set_num_threads(5)
        out = {}
        for method in ("sft", "reasoning"):
            folder = getattr(args, method)
            if folder is not None:
                out[method] = run(method, folder, items, args.batch)
        check(out, "Pass --sft and/or --reasoning")
        if args.limit is not None:
            print("Smoke run only", {k: len(v) for k, v in out.items()})
            return
        if args.dataset == "reward":
            from reward_metrics import report

            check(len(out) == 2, "Both checkpoints are required for the full paired report")
            result = report(rows, out)
        else:
            result = {name: binary(rows, outputs) for name, outputs in out.items()}
        print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
