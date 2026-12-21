"""Apply a frozen reader to each of the three images of each recorded endpoint.
No simulator installation needed. Outputs contain individual responses. Keep them private.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "e6_geometry"))
from cohorts import digest, load, require
from samples import HEADS

HERE = Path(__file__).resolve().parent
LOCK = "95a3341327eaa16798f41fbf1ed1ce8b6cfc07a3e51f17956faf28f2e7396480"
SUITES = ("idb", "ood")


def inputs(folder, i, r):
    frames = []
    files = []
    for suite in SUITES:
        f = folder / suite / f"{i:05d}.npz"
        with np.load(f, allow_pickle=False) as z:
            require(
                z["receipt"] == r["check"] and z["source"] == digest(HERE / "render.py"), "Render receipt"
            )
            require(z["offsets"].tolist() == [5, 4, 1, 0], "Context times")
            if not frames:
                frames.append(z["original"])
            require(np.array_equal(frames[0], z["original"]), "Original images differ")
            frames.append(z["frames"])
        files.append(digest(f))
    view = np.stack(frames)
    require(view.shape == (3, 4, 128, 128, 3) and view.dtype == np.uint8, "Expected four 128 px views")
    return view, files


def run(args):
    require(not args.out.resolve().is_relative_to(HERE.parents[2]), "Use private output")
    index = args.manifest / "index.json"
    require(digest(index) == load(HERE.parent / "numbers/full_targets.json")["manifest"], "Study manifest")
    rows = load(index)
    ids = [i for i, r in enumerate(rows) if r["split"] == "prospective"]
    require(len(ids) == 300, "Wrong number of cases")
    lock = HERE.parent / "numbers/lock.json"
    torch.set_num_threads(3)
    if args.reader == "combined":
        from predict import GoalReader

        model = GoalReader(args.models, lock, LOCK, args.device)
    else:
        from predict_qwen import HardQReader

        require(args.base and args.device == "cuda", "Use the Qwen base with CUDA")
        model = HardQReader(args.models, args.base, lock, LOCK)
    # Apply the same permutation to the three views. Keep CNN batch composition fixed.
    pairs = np.random.default_rng(20122026).permutation(len(ids) * 2)
    scores = np.zeros((len(ids), 3, 2, 2), dtype=float)
    hashes = np.empty((len(ids), 2), dtype="U64")
    for start in range(0, len(pairs), 64):
        ix = pairs[start : start + 64]
        tasks = []
        chunk = []
        for entry in ix:
            j, offset = divmod(int(entry), 2)
            case = ids[j]
            frames, files = inputs(args.frames, case, rows[case])
            hashes[j] = files
            chunk.append(frames[:, [offset, offset + 2]])
            tasks.append(rows[case]["task"])
        images = np.stack(chunk)
        active = np.asarray([[*HEADS[t]] + [0] * (2 - len(HEADS[t])) for t in tasks], dtype=np.int64)
        for view in range(3):
            if args.reader == "combined":
                values = model.margins(images[:, view], active)
            else:
                values = np.zeros((len(ix), 2))
                for j, task in enumerate(tasks):
                    values[j, : len(HEADS[task])] = model.read(task, images[j, view, 1])["raw_margins"]
            scores[ix // 2, view, ix % 2] = values
        print(args.reader, start + len(ix), "of", len(pairs), "observations in each view", flush=True)
    require(np.isfinite(scores).all(), "Invalid output")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez(
            f,
            ids=ids,
            scores=scores,
            reader=args.reader,
            device=args.device,
            files=hashes,
            lock=LOCK,
            source=digest(Path(__file__)),
            manifest=digest(index),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "models", "frames", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--reader", choices=("combined", "hardq"), required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(p.parse_args())
