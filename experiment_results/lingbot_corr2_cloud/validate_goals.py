"""Exploratory, episode-disjoint goal-labeler comparison on saved LingBot captures."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import terminal
from corr2 import goal, stats, vlm
from corr2.load import frames, upright

MODELS = {"q25": (vlm.REPO, vlm.REV),
          "q3": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")}
VIEWS = ("original", "small", "visual", "pair", "inverted")
SOURCES = ("real", "rt")


def split(episodes):
    """One development episode per suite and base task. Never select on outcomes."""
    groups = defaultdict(list)
    for ep in episodes:
        groups[ep.suite, ep.task].append(ep.stem)
    dev = {min(names, key=lambda name: hashlib.sha256(name.encode()).digest()) for names in groups.values()}
    if len({e.stem for e in episodes}) != len(episodes):
        raise ValueError("Duplicate episode")
    return {e.stem: "dev" if e.stem in dev else "test" for e in episodes}


def inputs(root, phase):
    for group, (episodes, _) in terminal.samples(root):
        assignment = split(episodes)
        for ep in episodes:
            if assignment[ep.stem] != phase:
                continue
            real, _, partial = terminal.endpoint(ep, root / f"{group}_eps")
            start = upright(frames([ep.jpg["real"][0, 0]], ep.cam), ep.cam)[0]
            indices = range(len(ep.it)) if phase == "test" else sorted({0, len(ep.it) - 1})
            points = [(src, int(ep.it[c, -1]), ep.jpg[src][c, -1]) for c in indices for src in SOURCES]
            if partial:
                points.append(("real", ep.T - 1, real))
            for src, step, raw in points:
                rgb = upright(frames([raw], ep.cam), ep.cam)[0]
                for entry, cols in vlm.units(ep):
                    row = dict(group=group, stem=ep.stem, task=ep.task, source=src, step=step,
                               stop=step == ep.T - 1, paired=step <= ep.it[-1, -1].item(),
                               question=entry[0], truth=bool(ep.pred[step, cols].all()))
                    yield row, entry, rgb, start


def view(entry, current, initial, mode):
    text = vlm.prompt(entry)
    if mode == "visual":
        text = ("Inspect the simulated scene. Judge the present physical state of the objects, "
                "even if the robot partly covers them. Do not predict what happens next. " + text)
    if mode == "inverted":
        current = current[::-1]
    if mode == "pair":
        text = ("Left: initial scene. Right: current scene. Compare the two and answer only about "
                "the right image. " + text)
        current = np.concatenate([initial, current], axis=1)
    if mode not in VIEWS:
        raise ValueError(mode)
    size = 224 if mode == "small" else 320 if mode == "pair" else 448
    return text, Image.fromarray(current).resize((size * (2 if mode == "pair" else 1), size), Image.BICUBIC)


def score(root, phase, model, modes, output):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    repo, rev = MODELS[model]
    net = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, dtype=torch.bfloat16).to("cuda").eval()
    proc = AutoProcessor.from_pretrained(repo, revision=rev)
    proc.tokenizer.padding_side = "left"
    batches = defaultdict(list)
    for row, entry, rgb, initial in inputs(root, phase):
        batches[entry].append((row, rgb, initial))
    for mode in modes:
        out = []
        for entry, items in batches.items():
            _, answers, pos = entry
            tokens = [proc.tokenizer.encode(a, add_special_tokens=False) for a in answers]
            if any(len(ids) != 1 for ids in tokens):
                raise ValueError(tokens)
            for i in range(0, len(items), vlm.BATCH):
                chunk = items[i:i + vlm.BATCH]
                texts, images = zip(*(view(entry, rgb, start, mode) for _, rgb, start in chunk))
                chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": texts[0]}]}]
                prompt = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                x = proc(text=[prompt] * len(chunk), images=list(images), padding=True, return_tensors="pt").to("cuda")
                if len(x.image_grid_thw) != len(chunk) or not ((x.input_ids == net.config.vision_start_token_id)
                                                              .sum(1) == 1).all():
                    raise ValueError("Each question requires exactly one image")
                with torch.inference_mode():
                    logits = net(**x, logits_to_keep=1, use_cache=False).logits[:, -1].float()
                raw = logits[:, [t[0] for t in tokens]].cpu().numpy()
                if not np.isfinite(raw).all():
                    raise ValueError("Nonfinite candidate logits")
                for (row, _, _), margin in zip(chunk, vlm.margins(raw, answers.index(pos)), strict=True):
                    out.append(dict(row, margin=float(margin)))
            print(phase, model, mode, entry[0], len(out), flush=True)
        terminal.write_json(output / f"{phase}-{model}-{mode}.json", out)


def metric(rows):
    y = np.array([r["truth"] for r in rows], dtype=bool)
    pred = np.array([r["margin"] > 0 for r in rows], dtype=bool)
    table = stats.table(pred, y)
    fpr = float(pred[~y].mean()) if (~y).any() else None
    ba = float(stats.balanced(pred, y)[0]) if y.any() and (~y).any() else None
    return dict(table, ba=ba, fpr=fpr, ties=sum(r["margin"] == 0 for r in rows),
                sufficient_negatives=bool((~y).sum() >= goal.MIN_NEG),
                validated=bool(ba is not None and ba >= goal.BA_MIN and (~y).sum() >= goal.MIN_NEG
                               and fpr <= goal.FPR_MAX))


def select(directory):
    candidates = {}
    reference = None
    for model in MODELS:
        for mode in VIEWS:
            rows = json.loads((directory / f"dev-{model}-{mode}.json").read_text())
            keys = [(r["stem"], r["source"], r["step"], r["question"], r["truth"]) for r in rows]
            if len(keys) != len(set(keys)) or (reference is not None and keys != reference):
                raise ValueError("Development cases differ")
            reference = keys
            results = {s: metric([r for r in rows if r["source"] == s]) for s in SOURCES}
            candidates[f"{model}-{mode}"] = results
    eligible = [k for k in candidates if not k.endswith("-inverted")]
    winner = max(eligible, key=lambda k: min(r["ba"] for r in candidates[k].values()))
    return {"winner": winner, "dev": candidates, "dev_episodes": sorted({k[0] for k in reference})}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("stage", choices=["q25", "q3", "test"])
    args = p.parse_args()
    args.output.mkdir(exist_ok=True)
    if args.stage == "test":
        decision = select(args.output)
        terminal.write_json(args.output / "decision.json", decision)
        print("Frozen selection", decision["winner"], flush=True)
        name, mode = decision["winner"].split("-")
        score(args.root, "test", name, [mode], args.output)
    else:
        score(args.root, "dev", args.stage, VIEWS, args.output)
