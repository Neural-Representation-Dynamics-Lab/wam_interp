"""Same-image endpoint replication with pretrained and three fine-tuned Qwen readers.

This supplement runs only after a separate check of every adapter. It does not
change the single-seed comparison, fit cutoffs or label generated frames.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cohorts import digest, load, require, save
from decision import calls, confusion, level
from outcomes import DRAWS, RESAMPLE_SEED, clusters, histories, paired, summarize_end
from predict_qwen import BASE_WEIGHTS
from samples import HEADS, samples

COMPARE = [
    ["q0", "base"],
    ["q1", "base"],
    ["q2", "base"],
    ["qmean", "base"],
    ["qmean", "q0"],
    ["rgb", "qmean"],
    ["both", "qmean"],
    ["combined", "qmean"],
]
SEEDS = (0, 1, 2)


def receipts(models):
    records = {}
    for seed in SEEDS:
        folder = models / f"hardq{seed}"
        fit = load(folder / "trained.json")
        require(fit["seed"] == seed and fit["steps"] == 1500, "Invalid Qwen replication")
        require(digest(folder / "adapter/adapter_model.safetensors") == fit["adapter"], "Adapter changed")
        if seed:
            ref = records["0"]["training"]
            for key in (
                "lr",
                "steps",
                "batch",
                "accumulation",
                "train_digest",
                "train_cases",
                "questions",
                "hard",
                "pools",
                "base",
            ):
                require(fit[key] == ref[key], f"Check Qwen recipe {key}")
            for key in ("reader.py", "data.py", "run.py"):
                require(fit["source"][key] == ref["source"][key], f"Check upstream revision {key}")
        records[str(seed)] = dict(training=fit, config=digest(folder / "adapter/adapter_config.json"))
    require(
        len({r["training"]["adapter"] for r in records.values()}) == len(SEEDS),
        "Expected distinct Qwen checkpoints",
    )
    return dict(seeds=records, comparisons=COMPARE, base_weights=BASE_WEIGHTS, batch=8, permutation=13383)


def positions(panel):
    # Select an identical five-image tail on successes and on timeouts.
    indices = np.stack([np.flatnonzero(panel.key[:, 5] == d) for d in (4, 3, 2, 1, 0)], axis=1)
    require(
        np.all(panel.key[indices, 0] == panel.ids[:, None]) and panel.real[indices].all(), "Tail membership"
    )
    require((np.diff(panel.key[indices, 2], axis=1) == 1).all(), "Terminal clock")
    return indices


def run_qwen(args, spec, panel, ix):
    from gr3 import reader
    from peft import PeftModel

    require(spec == receipts(args.models), "Supplemental weights or controls changed")
    require(
        digest(Path(reader.__file__)) == spec["seeds"]["0"]["training"]["source"]["reader.py"],
        "Incorrect Qwen source",
    )
    with (args.base / "model.safetensors").open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == spec["base_weights"], "Wrong base")
    reader.REPO = str(args.base)
    data = samples(args.manifest, args.geometry, args.split)
    real = np.flatnonzero(panel.real)
    require(
        np.array_equal(panel.key[real], data.key) and np.array_equal(panel.y[real], data.y),
        "Misaligned real images",
    )
    pixels = data.pixels[np.searchsorted(real, ix.ravel()), 1]
    del data
    clock, unit = np.where(panel.y[ix.ravel()] >= 0)
    questions = load(Path(__file__).with_name("questions.json"))
    q = [questions[HEADS[t][j]] for t, j in zip(panel.key[ix.ravel()[clock], 1], unit, strict=True)]
    shuffle = np.random.default_rng(spec["permutation"]).permutation(len(clock))
    torch.manual_seed(0)
    folder = args.scores / args.split / "qwen-repeats"
    folder.mkdir(exist_ok=False)
    records = {}
    answers = {}
    for name in ("base", "q0", "q1", "q2"):
        net, proc, yn = reader.load("cuda", False)
        if name != "base":
            net = PeftModel.from_pretrained(net, args.models / ("hardq" + name[1:]) / "adapter")
        net.eval()
        scores = np.zeros(panel.y.shape, dtype=float)
        for i in range(0, len(shuffle), 512):
            sub = shuffle[i : i + 512]
            frames = [[Image.fromarray(pixels[clock[k]])] for k in sub]
            margins = reader.margins(net, proc, yn, frames, [q[k] for k in sub], "cuda", spec["batch"])
            scores[ix.ravel()[clock[sub]], unit[sub]] = margins
        require(np.isfinite(scores).all(), "Nonfinite Qwen scores")
        target = folder / f"{name}.npz"
        np.savez_compressed(target, key=panel.key[ix], margins=scores[ix])
        records[name] = digest(target)
        answers[name] = scores
        print(args.split, name, len(shuffle), "question images", flush=True)
        del net, proc, yn
        gc.collect()
        torch.cuda.empty_cache()
    return answers, records


def summarize(panel, scores, runs):
    short = copy.copy(panel)
    short.early = panel.key[:, 5] > 0
    ix = positions(panel)
    valid = panel.y[ix] >= 0
    all_scores = {key: scores[key] for key in ("rgb", "both", "combined", "hardq")}
    all_scores.update(runs)
    all_scores["qmean"] = np.mean([runs[f"q{i}"] for i in SEEDS], axis=0)
    methods = {}
    for name, values in all_scores.items():
        answer = calls(level(values, panel.y >= 0), (0.0, 0.0))
        history = histories(short, answer)
        totals = {label: summarize_end(short, answer, history, use) for label, use in panel.groups()}
        clock = {}
        for label, mask in (("success", panel.success), ("timeout", ~panel.success)):
            clock[label] = answer[ix[mask]].sum(0).astype(int).tolist()
        questions = confusion(panel.y[ix][valid], (values[ix][valid] > 0))
        methods[name] = dict(zero=totals.pop("all"), by_group=totals, yes=clock, questions=questions)
    x, y = runs["q0"][ix], scores["hardq"][ix]
    close = dict(
        max_absolute_difference=float(np.abs(x[valid] - y[valid]).max()),
        changed_units=int(((x[valid] > 0) != (y[valid] > 0)).sum()),
        changed_frames=int((np.all((x > 0) | ~valid, axis=-1) != np.all((y > 0) | ~valid, axis=-1)).sum()),
    )
    blocks = clusters(short, all_scores)
    return dict(
        methods=methods,
        seed0_batch_check=close,
        paired=dict(blocks=blocks, draws=DRAWS, seed=RESAMPLE_SEED, contrasts=paired(blocks, COMPARE)),
    )


def main(args):
    from freeze import code_hashes, extract

    require(digest(args.lock) == args.commitment, "Unexpected release lock")
    lock = load(args.lock)
    require(lock["analysis"] == code_hashes(), "Scoring code changed")
    panel, scores, _, _, _ = extract(args, args.split, lock)
    runs, records = run_qwen(args, lock["qwen_repeats"], panel, positions(panel))
    result = summarize(panel, scores, runs)
    save(
        args.out,
        dict(split=args.split, panel=panel.digest, commitment=args.commitment, scores=records, **result),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "geometry", "scores", "base", "models", "hardq", "lock", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--commitment", required=True)
    cli.add_argument("--split", choices=("test", "prospective"), required=True)
    main(cli.parse_args())
