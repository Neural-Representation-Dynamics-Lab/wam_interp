"""Re-train the PR 56 hardq recipe on our matched images. Requires PR 56 on PYTHONPATH."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from PIL import Image
import torch

from cohorts import digest, load, require, save
from samples import samples, STREAMS

REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"


class Images(SimpleNamespace):
    def image(self, i):
        return Image.fromarray(self.images[i])


def cases(panel, folders):
    from gr3 import data

    out = []
    ids, first, sizes = np.unique(panel.key[:, 0], return_index=True, return_counts=True)
    for i, start, size in zip(ids, first, sizes, strict=True):
        r = panel.index[i]
        path = Path(folders[r["panel"]]) / "runs" / r["case"] / r["archive"]
        meta = load(path.with_suffix(".json"))
        with np.load(path, allow_pickle=False) as z:
            questions, full = data.units(r["task"], meta["predicates"], z["pred"])
        steps = panel.key[start : start + size, 2]
        y = full[steps]
        require(
            np.all(panel.key[start : start + size, 0] == i)
            and np.array_equal(y, panel.y[start : start + size, : len(questions)]),
            "Wrong rollouts",
        )
        out.append(
            Images(
                steps=steps,
                questions=questions,
                y_all=full,
                y=y,
                images=panel.pixels[start : start + size, 1],
            )
        )
    return out


def fit(args, model, proc, yn):
    from gr3 import data, reader, run

    panel = samples(args.manifest, args.geometry, "train")
    rs = cases(panel, load(args.manifest / "roots.json"))
    ex = data.examples(rs)
    groups = run.pools(rs, ex, "hardq")
    print(
        "Training",
        len(rs),
        "rollouts",
        len(ex["r"]),
        "questions",
        len(groups),
        "nonempty pools",
        flush=True,
    )
    require(len(groups) > 0, "Missing hard negatives")
    rng = np.random.default_rng(args.seed)
    tic = time.monotonic()

    def progress():
        iterator = run.batches(rs, ex, "hardq", None, False, args.steps * 4, 4, rng)
        for i, batch in enumerate(iterator):
            if i % 100 == 0:
                print(
                    "step",
                    i // 4,
                    "elapsed",
                    round(time.monotonic() - tic, 1),
                    "peak",
                    round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    flush=True,
                )
            yield batch

    losses = reader.train(model, proc, yn, progress(), "cuda", 2e-5, 4)
    require(len(losses) == args.steps * 4 and np.isfinite(losses).all(), "Failed optimization")
    model.save_pretrained(args.out / "adapter", safe_serialization=True)
    info = dict(
        seed=args.seed,
        steps=args.steps,
        batch=4,
        accumulation=4,
        lr=2e-5,
        train_digest=panel.digest,
        train_cases=len(rs),
        questions=len(ex["r"]),
        pools=len(groups),
        hard=int(ex["h"].sum()),
        loss=float(np.mean(losses[-100:])),
        seconds=time.monotonic() - tic,
        base=REVISION,
        adapter=digest(args.out / "adapter" / "adapter_model.safetensors"),
        source={
            Path(f).name: digest(Path(f)) for f in [__file__, reader.__file__, data.__file__, run.__file__]
        },
    )
    save(args.out / "trained.json", info)


def evaluate(args, model, proc, yn, split):
    from gr3 import reader, data

    panel = samples(args.manifest, args.geometry, split, streams=STREAMS)
    roots = load(args.manifest / "roots.json")
    by_task = {}
    for row in panel.index:
        t = row["task"]
        if t not in by_task:
            f = Path(roots[row["panel"]]) / "runs" / row["case"] / row["archive"]
            by_task[t] = list(
                dict.fromkeys(data.question(t, q) for q in load(f.with_suffix(".json"))["predicates"])
            )
    ix, unit = np.where(panel.y >= 0)
    # No outcome, timing, source, or previous example is passed to the reader.
    scores = np.zeros_like(panel.y, dtype=float)
    order = np.random.default_rng(13383).permutation(len(ix))
    tic = time.monotonic()
    for k in range(0, len(order), 512):
        b = order[k : k + 512]
        images = [[Image.fromarray(panel.pixels[i, 1])] for i in ix[b]]
        qs = [by_task[t][u] for t, u in zip(panel.task[ix[b]], unit[b], strict=True)]
        scores[ix[b], unit[b]] = reader.margins(model, proc, yn, images, qs, "cuda", args.eval_batch)
        if k % 4096 == 0:
            print("score", split, k, len(order), round(time.monotonic() - tic, 1), flush=True)
    require(np.isfinite(scores).all(), "Invalid predictions")
    np.savez_compressed(
        args.out / (split + ".npz"), key=panel.key, truth=panel.y, score=scores, inputs=panel.digest
    )
    print("scored", split, len(order), time.monotonic() - tic, flush=True)


def main(args):
    from gr3 import reader

    model_path = args.base
    reader.REPO = str(model_path)
    torch.manual_seed(args.seed)
    if args.fit:
        audit = load(args.audit)
        require(not any(audit["overlaps"].values()), "Cross-split images")
        require(audit["manifest"] == digest(args.manifest / "index.json"), "Manifest changed")
        args.out.mkdir(exist_ok=False, parents=True)
        model, proc, yn = reader.load("cuda", True)
        fit(args, model, proc, yn)
        del model, proc, yn
        gc.collect()
        torch.cuda.empty_cache()
    if args.evaluate:
        from peft import PeftModel

        info = load(args.out / "trained.json")
        require(
            info["adapter"] == digest(args.out / "adapter" / "adapter_model.safetensors"),
            "Adapter mismatch",
        )
        base, proc, yn = reader.load("cuda", False)
        model = PeftModel.from_pretrained(base, args.out / "adapter").eval()
        for split in args.evaluate:
            evaluate(args, model, proc, yn, split)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "geometry", "out", "base", "audit"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--fit", action="store_true")
    cli.add_argument("--evaluate", nargs="+", choices=["dev", "test", "prospective"])
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--steps", type=int, default=1500)
    cli.add_argument("--eval-batch", type=int, default=12)
    main(cli.parse_args())
