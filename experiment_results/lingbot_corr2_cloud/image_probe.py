"""Exploratory goal readability diagnostic. Leave each start out, including its entire video and reconstruction."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import goal_report
import terminal
from corr2 import vlm
from corr2.load import frames, upright
from validate_goals import metric


def feature(frame):
    # One 128 px view, 4 x 4 area averages. Normalize global exposure and contrast.
    rgb = frame.astype(float).reshape(32, 4, 32, 4, 3).mean((1, 3)).ravel()
    rgb -= rgb.mean()
    return rgb / max(1e-8, np.linalg.norm(rgb))


def predict(x, y, starts, trainable=None):
    """Class-balanced ridge regression in the sample space, with unpenalized intercept."""
    out = np.full(len(starts), np.nan)
    available = np.ones(len(y), dtype=bool) if trainable is None else np.asarray(trainable, bool)
    kernel = x @ x.T
    for start in sorted(set(starts)):
        held = starts == start
        train = ~held & available
        labels = y[train]
        if not labels.any() or labels.all():
            continue
        weights = np.where(labels, .5 / labels.sum(), .5 / (~labels).sum())
        gram = kernel[train][:, train]
        center = gram @ weights
        gram = gram - center[:, None] - center[None, :] + weights @ center
        alpha = np.linalg.solve(gram + .01 * np.diag(1 / weights), 2. * labels - 1.)
        test = kernel[held][:, train]
        out[held] = (test - (test @ weights)[:, None] - center[None, :] + weights @ center) @ alpha
    return out


def collect(episodes, directory, samples, training=True):
    for ep in episodes:
        real, _, partial = terminal.endpoint(ep, directory)
        frames_at = [(s, int(t), ep.jpg[s][c, -1], True)
                     for c, t in enumerate(ep.it[:, -1]) for s in ("real", "rt")]
        if partial:
            frames_at.append(("real", ep.T - 1, real, False))
            if not training:
                jpeg = (directory.parent / "terminal_rt" / f"{ep.stem}.jpg").read_bytes()
                frames_at.append(("rt", ep.T - 1, jpeg, False))
        for s, step, data, paired in frames_at:
            rgb = upright(frames([data], ep.cam), ep.cam)[0]
            feat = feature(rgb)
            for (question, _, _), columns in vlm.units(ep):
                row = {"question": question, "stem": ep.stem, "source": s, "step": step, "stop": step == ep.T - 1,
                       "train": training, "pad": int((-step) % 4) if not paired else 0,
                       "paired": paired, "truth": bool(ep.pred[step, columns].all())}
                samples[question].append((row, feat, ep.cluster))


def evaluate(episodes, directory, test=None):
    samples = defaultdict(list)
    collect(episodes, directory, samples)
    if test is not None:
        episodes, path = test
        collect(episodes, path, samples, training=False)
    result = {}
    for mode in ("image", "clock"):
        predictions, missing = [], []
        for question, cases in samples.items():
            rows, features, clusters = zip(*cases)
            x = np.stack(features) if mode == "image" else np.array([[r["step"] / 400.] for r in rows])
            margins = predict(x, np.array([r["truth"] for r in rows]), np.array(clusters),
                              [r["train"] for r in rows])
            for r, m in zip(rows, margins, strict=True):
                if test is not None and r["train"]:
                    continue
                if np.isfinite(m):
                    predictions.append(dict(r, margin=float(m)))
                else:
                    missing.append((r["stem"], question))
        # An untrainable fold is never converted to a negative or a complete goal.
        dropped = {stem for stem, _ in missing}
        usable = [r for r in predictions if r["stem"] not in dropped]
        factors = {ep.stem: ep.factor or "id" for ep in episodes if ep.stem not in dropped}
        result[mode] = {"untrainable": sorted(dropped), "scored": goal_report.summary(usable, factors) if usable else None}
        if test is not None:
            result[mode]["terminal_reconstruction"] = terminal_metrics(usable)
    return result


def terminal_metrics(rows):
    grouped = defaultdict(list)
    for r in rows:
        if r["stop"] and r["source"] == "rt":
            grouped[r["stem"]].append(r)
    values = [{"margin": min(x["margin"] for x in rs), "truth": all(x["truth"] for x in rs),
               "pad": rs[0]["pad"]} for rs in grouped.values()]
    return {str(pad): metric([v for v in values if v["pad"] == pad]) for pad in range(4)}


def repeats(root, directory):
    from repeat_trajectories import SEEDS, episode, validate

    result = {}
    for g, (eps, _) in terminal.samples(root):
        for seed in SEEDS:
            folder = directory / f"repeat-{g}-{seed}"
            test = []
            for orig in eps:
                f = folder / "episodes" / (orig.stem.removesuffix("_s42") + f"_s{seed}.npz")
                ep = episode(f)
                validate(ep, folder, orig, seed)
                if ep.cluster != orig.cluster:
                    raise ValueError("Episode cluster changed with the seed")
                test.append(ep)
            result[f"{g}_{seed}"] = evaluate(eps, root / f"{g}_eps", (test, folder / "episodes"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=Path)
    args = parser.parse_args()
    if args.repeats:
        results = repeats(args.root, args.repeats)
    else:
        results = {g: evaluate(eps, args.root / f"{g}_eps") for g, (eps, _) in terminal.samples(args.root)}
    terminal.write_json(args.output, results)
