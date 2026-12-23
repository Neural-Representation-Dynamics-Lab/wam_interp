"""BL1: pretrained robot reward models as goal-reader baselines on the GR3 success transitions.

For each held-out success transition (data.transitions on the test split) two clips are judged at their last frame:
the rollout's rendered frames with step <= s and with step <= s-1. Robometer gives per-frame success and progress;
RoboReward gives an end-of-episode score 1-5 (its authors' prompt, via Robometer's baselines/roboreward.py).
Writes OUT/rows.json (one row per transition, both clips) and OUT/summary.json (same transition metrics as read.py).

    python scripts/gr3/baselines.py --model robometer|roboreward --path HF_ID --frames FRAMES --out OUT [--limit N]
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

from gr3 import data

# LIBERO-10 task language (the suite's bddl files; task ids as in frames.py).
INSTRUCTIONS = [
    "put both the alphabet soup and the tomato sauce in the basket",
    "put both the cream cheese box and the butter in the basket",
    "turn on the stove and put the moka pot on it",
    "put the black bowl in the bottom drawer of the cabinet and close it",
    "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "pick up the book and place it in the back compartment of the caddy",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "put both the alphabet soup and the cream cheese box in the basket",
    "put both moka pots on the stove",
    "put the yellow and white mug in the microwave and close it",
]


def clips(rs):
    """Per transition: (rollout, frames [T, H, W, 3] up to s, frames up to s-1)."""
    out = []
    for k, at, before in data.transitions(rs):
        r = rs[k]
        im = np.stack([np.asarray(r.image(i)) for i in range(at + 1)])  # [T, 224, 224, 3]; steps ascending
        out.append((r, im, im[: before + 1]))
    return out


def robometer(path):
    # Workaround: robometer/utils/setup_utils.py imports unsloth at the top, but only training loads use it.
    sys.modules.setdefault("unsloth", types.SimpleNamespace(FastVisionModel=None))
    from robometer.data.dataset_types import ProgressSample, Trajectory
    from robometer.evals.eval_server import compute_batch_outputs
    from robometer.utils.save import load_model_from_hf
    from safetensors.torch import load_file
    from transformers import AutoConfig, Qwen3VLModel
    from robometer.utils import setup_utils
    from robometer.utils.setup_utils import setup_batch_collator

    # Loading workarounds, both for this PC (10 GB RAM, 12 GB GPU), not changes to the model:
    # (1) the released config sets use_unsloth for loading too: load with plain transformers;
    # (2) the Qwen3-VL base is built from its config on the GPU, then the checkpoint loads one shard at a time
    #     (Robometer's loader holds full CPU copies of the base and the checkpoint at once). Every model weight must
    #     come from the checkpoint (checked below).
    orig = setup_utils.setup_model_and_processor

    def build(cfg, ckpt, *args, **kw):
        cfg.use_unsloth = False
        tok, proc, model = orig(cfg, None, *args, **kw)
        print("model built", flush=True)
        model.to("cuda")
        keys, seen = set(model.state_dict()), set()
        for f in sorted(Path(ckpt).glob("model*.safetensors")):
            sd = load_file(str(f))  # one shard on CPU (<= 5 GB), copied into the GPU weights
            unexpected = {k for k in set(sd) - keys if not k.startswith("similarity_head.")}  # unused at inference
            if unexpected:
                raise ValueError(f"{f.name}: {len(unexpected)} checkpoint keys not in the model, e.g. {sorted(unexpected)[:3]}")
            model.load_state_dict(sd, strict=False)
            seen |= set(sd)
            print(f"{f.name}: {len(sd)} tensors", flush=True)
            del sd
        if keys - seen:
            raise ValueError(f"{len(keys - seen)} model weights not in the checkpoint, e.g. {sorted(keys - seen)[:3]}")
        print(f"loaded {len(seen)} tensors from {ckpt}", flush=True)
        return tok, proc, model

    setup_utils.setup_model_and_processor = build
    def empty_base(cfg, dtype, extra, bnb):  # built from config on the GPU: its weights all come from the checkpoint
        with torch.device("cuda"):
            return Qwen3VLModel._from_config(AutoConfig.from_pretrained(cfg.base_model_id), torch_dtype=dtype, **extra)

    setup_utils._load_base_model_standard = empty_base

    dev = torch.device("cuda")
    cfg, tok, proc, model = load_model_from_hf(model_path=path, device=dev)
    model.eval()
    coll = setup_batch_collator(proc, tok, cfg, is_eval=True)
    loss = getattr(cfg, "loss", None)
    discrete = loss is not None and getattr(loss, "progress_loss_type", "l2").lower() == "discrete"
    bins = getattr(loss, "progress_discrete_bins", None) or getattr(cfg.model, "progress_discrete_bins", 10)

    def judge(frames, task):
        traj = Trajectory(frames=frames, frames_shape=tuple(frames.shape), task=task, id="0",
                          metadata={"subsequence_length": len(frames)}, video_embeddings=None)
        b = coll([ProgressSample(trajectory=traj, sample_type="progress")])["progress_inputs"]
        b = {k: v.to(dev) if hasattr(v, "to") else v for k, v in b.items()}
        with torch.no_grad():
            res = compute_batch_outputs(model, tok, b, sample_type="progress", is_discrete_mode=discrete, num_bins=bins)
        succ = np.asarray(res["outputs_success"]["success_probs"][0], dtype=float)
        prog = np.asarray(res["progress_pred"][0], dtype=float)
        return {"score": float(succ[-1]), "complete": bool(succ[-1] > 0.5), "progress": float(prog[-1])}

    return judge


def roboreward(path):
    from robometer.evals.baselines.roboreward import RoboReward

    m = RoboReward(model_path=path, max_new_tokens=128, use_unsloth=False)
    parsed = []
    orig = m._parse_score
    m._parse_score = lambda text: parsed.append(orig(text)) or parsed[-1]

    def judge(frames, task):
        v = m.compute_progress(frames, task)[0]  # the repo maps score 1-5 to score / 4 - 0.25
        s = int(round((v + 0.25) * 4))
        return {"score": s, "complete": s == 5, "complete_ge4": s >= 4, "parsed": parsed[-1] is not None}

    return judge


def adjacent_ba(rows, key):
    at = np.array([r["at"][key] for r in rows])
    bef = np.array([r["before"][key] for r in rows])
    return float((at.mean() + (1 - bef.mean())) / 2)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def summarize(rows):
    def block(rs, key):
        return {"n": len(rs), "both_correct": sum(r["at"][key] and not r["before"][key] for r in rs),
                "complete_at_success": sum(r["at"][key] for r in rs),
                "complete_one_before": sum(r["before"][key] for r in rs), "adjacent_ba": adjacent_ba(rs, key)}

    keys = [k for k in rows[0]["at"] if k.startswith("complete")]
    out = {k: block(rows, k) for k in keys}
    out["by_policy"] = {p: block([r for r in rows if r["policy"] == p], "complete")
                        for p in sorted({r["policy"] for r in rows})}
    out["auroc_at_vs_before"] = auroc([r["at"]["score"] for r in rows], [r["before"]["score"] for r in rows])
    if "progress" in rows[0]["at"]:
        d = np.array([r["at"]["progress"] - r["before"]["progress"] for r in rows])
        out["progress_at_minus_before"] = {"mean": float(d.mean()), "frac_positive": float((d > 0).mean())}
    if "parsed" in rows[0]["at"]:
        out["unparsed_clips"] = sum(not r[c]["parsed"] for r in rows for c in ("at", "before"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("robometer", "roboreward"), required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="smoke test: first N transitions")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rs = [r for r in data.load_dir(a.frames) if r.split == "test"]
    cs = clips(rs)[: a.limit]
    judge = {"robometer": robometer, "roboreward": roboreward}[a.model](a.path)
    rows = []
    for n, (r, at, before) in enumerate(cs):
        task = INSTRUCTIONS[r.task]
        rows.append({"name": r.name, "task": r.task, "policy": r.policy, "frames_at": len(at),
                     "at": judge(at, task), "before": judge(before, task)})
        if n % 25 == 0:
            print(f"{n}/{len(cs)} {rows[-1]}", flush=True)
    (a.out / "rows.json").write_text(json.dumps(rows, indent=1))
    from huggingface_hub import HfApi

    summ = {"model": a.model, "path": a.path, "revision": HfApi().model_info(a.path).sha, "n": len(rows),
            **summarize(rows)}
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
