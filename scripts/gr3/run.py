"""Goal reader v3, one arm: train (or not) the Qwen3-VL yes/no reader on the train starts, score every held-out frame.

Arms (G1): zero = the pretrained model, no training; base = LoRA on balanced Yes/No examples with random negatives;
hard = the same, with half of the negatives 1-5 steps before the question turns true; hardq = hard with each batch
drawn from one question, questions equally often (per-question balance). --codec DIR (G2) replaces each
training frame by its video-codec round trip (gr3/codec.py output) with probability 1/2. --pair (G7) shows the reader the
previous rendered frame and the current one (the first frame is paired with itself).
Writes OUT/scores.npz (margins of every test example; CORR2 real / rt / imag margins with --corr2) and OUT/summary.json
(threshold 0, and the one-switch decoding of G5).

    python scripts/gr3/run.py --data FRAMES --out OUT --arm hard --steps 1500 --bs 4 --accum 4 --lr 2e-5 --seed 0 \
        [--codec RT_DIR] [--corr2 EP_DIR...] [--limit N]
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from corr2.load import episode, grid, upright
from gr3 import data, metrics, reader, temporal


def pools(rs, ex, arm):
    """Index pools per draw: [positives, negatives...]; 'hardq' keeps them per question (each question equally often)."""
    pos, hard, easy, neg = ex["y"], ex["h"], ~ex["y"] & ~ex["h"], ~ex["y"]
    kinds = [pos, hard, easy] if arm in ("hard", "hardq") else [pos, neg]
    if arm != "hardq":
        return [[np.flatnonzero(m) for m in kinds]]
    q = np.array([rs[k].questions[u] for k, u in zip(ex["r"], ex["u"])])
    out = []
    for t in sorted(set(q)):
        ps = [np.flatnonzero(m & (q == t)) for m in kinds]
        if all(len(p) for p in ps):  # questions with no positives or no near-change negatives (stove starts on) skip
            out.append(ps)
    return out


def frames(i, pair):
    """Frame indices shown for frame i: [i], or [previous, i]."""
    return [max(i - 1, 0), i] if pair else [i]


def batches(rs, ex, arm, codec, pair, steps, bs, rng):
    groups = pools(rs, ex, arm)
    for _ in range(steps):
        g = groups[rng.integers(len(groups))]
        idx = [rng.choice(g[0], bs // 2)]
        idx += [rng.choice(g[1], bs // 4), rng.choice(g[2], bs // 4)] if len(g) == 3 else [rng.choice(g[1], bs // 2)]
        idx = np.concatenate(idx)
        imgs = []
        for j in idx:
            r, i = rs[ex["r"][j]], ex["i"][j]
            use_rt = codec is not None and rng.random() < 0.5
            imgs.append([Image.open(io.BytesIO(codec[r.name][f])).convert("RGB") if use_rt else r.image(f)
                         for f in frames(i, pair)])
        yield imgs, [rs[ex["r"][j]].questions[ex["u"][j]] for j in idx], ex["y"][idx]


def score(model, proc, yn, rs, ex, pair, device, bs):
    out = []
    for c in range(0, len(ex["r"]), 512):  # decode images in chunks to bound memory
        sl = slice(c, c + 512)
        imgs = [[rs[k].image(f) for f in frames(i, pair)] for k, i in zip(ex["r"][sl], ex["i"][sl])]
        qs = [rs[k].questions[u] for k, u in zip(ex["r"][sl], ex["u"][sl])]
        out.append(reader.margins(model, proc, yn, imgs, qs, device, bs))
    return np.concatenate(out)


def corr2_eval(model, proc, yn, dirs, pair, dev, bs):
    """Latent-end frames of CORR2 episodes, one episode at a time: margins per stream vs executed truth."""
    out = {"y": [], "q": [], "ep": [], **{s: [] for s in ("real", "rt", "imag")}}
    for f in sorted(p for d in dirs for p in Path(d).glob("*.npz")):
        e = episode(f)
        g = grid(e)
        q, y = data.units(e.task, e.meta["predicates"], e.pred[e.it[g]])  # y [n, U]
        qs = [u for _ in range(len(y)) for u in q]
        for s in ("real", "rt", "imag"):
            ims = [Image.fromarray(upright(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")), e.cam))
                   for b in e.jpg[s][g]]
            groups = [[ims[f] for f in frames(j, pair)] for j in range(len(ims))]
            out[s].append(reader.margins(model, proc, yn, [g for g in groups for _ in q], qs, dev, bs))
        out["y"].append(y.ravel())
        out["q"] += qs
        out["ep"] += [e.stem] * y.size
    return {k: np.concatenate(v) if k in ("y", "real", "rt", "imag") else np.array(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--data", "--out"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--arm", choices=("zero", "base", "hard", "hardq"), required=True)
    for k in ("--steps", "--bs", "--accum", "--seed"):
        ap.add_argument(k, type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--codec", type=Path)
    ap.add_argument("--pair", action="store_true")
    ap.add_argument("--corr2", nargs="+", default=[])
    ap.add_argument("--limit", type=int, help="smoke test: first N rollouts of each split")
    a = ap.parse_args()
    if a.bs % 4:
        ap.error("--bs must be a multiple of 4 (half positives, a quarter each of hard and easy negatives)")
    a.out.mkdir(parents=True, exist_ok=True)
    rng, dev = np.random.default_rng(a.seed), "cuda"
    torch.manual_seed(a.seed)
    rs = data.load_dir(a.data)
    tr = [r for r in rs if r.split == "train"][:a.limit]
    te = [r for r in rs if r.split == "test"][:a.limit]
    ex_tr, ex_te, pairs = data.examples(tr), data.examples(te), data.transitions(te)
    codec = None
    if a.codec:
        codec = {f.stem: np.load(f, allow_pickle=True)["jpg"] for f in a.codec.glob("*.npz")}
        if missing := {r.name for r in tr} - set(codec):
            raise ValueError(f"no codec frames for {len(missing)} training rollouts")
    model, proc, yn = reader.load(dev, lora=a.arm != "zero")
    t = time.time()
    losses = [] if a.arm == "zero" else reader.train(
        model, proc, yn, batches(tr, ex_tr, a.arm, codec, a.pair, a.steps * a.accum, a.bs, rng), dev, a.lr, a.accum)
    t_train = time.time() - t
    m = score(model, proc, yn, te, ex_te, a.pair, dev, 2 * a.bs)
    out = {"margin": m, **{f"ex_{k}": v for k, v in ex_te.items()}, "rollouts": np.array([r.name for r in te])}
    summ = {"arm": a.arm, "codec": str(a.codec) if a.codec else None, "pair": a.pair, "steps": a.steps, "bs": a.bs, "accum": a.accum, "lr": a.lr,
            "seed": a.seed, "n_train_rollouts": len(tr), "n_test_rollouts": len(te), "n_train_ex": len(ex_tr["y"]),
            "n_hard_train": int(ex_tr["h"].sum()), "train_s": t_train, "loss_last100": float(np.mean(losses[-100:])) if losses else None,
            "frame": metrics.summary(te, ex_te, m > 0, pairs),
            "one_switch": metrics.summary(te, ex_te, temporal.decode(ex_te, m), pairs)}
    if a.corr2:
        c = corr2_eval(model, proc, yn, a.corr2, a.pair, dev, 2 * a.bs)
        summ["corr2"] = {"n": int(len(c["y"])), "n_pos": int(c["y"].sum()),
                         **{s: metrics.ba(c["y"], c[s] > 0) for s in ("real", "rt", "imag")}}
        out.update({f"corr2_{k}": v for k, v in c.items()})
    np.savez(a.out / "scores.npz", **out)
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    if losses:
        np.save(a.out / "losses.npy", np.array(losses))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("frame", "one_switch")}, default=float))
    for k in ("frame", "one_switch"):
        s = summ[k]
        print(k, "BA", s["ba_all"], "near-neg yes", s["near_neg_yes"], "change F1", s["change"]["f1"],
              "transition", {x: s["transition"][x] for x in ("n", "both_correct", "complete_one_before")})


if __name__ == "__main__":
    main()
