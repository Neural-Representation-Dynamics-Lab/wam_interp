"""Matched training arms for the E6 physical supervision study."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from cohorts import digest, load, require, save
from reader import ARMS, Visual, V23, V23_CUTS, channels, constraint_mask
from samples import samples
from targets import SCALES


def draws(panel, seed, count, batch, schedule=False):
    """Draw an adjacent pair together but train both decisions independently."""
    rng = np.random.default_rng(seed)
    require(batch % 8 == 0, "Need an integer number of blocks")
    terminal = np.flatnonzero(panel.key[:, 5] == 0)
    full = (panel.y != 0).all(1)
    positive = terminal[full[terminal]]
    negative = terminal[~full[terminal]]
    prev = {k: i for i, (k, _, _, _, _, d) in enumerate(panel.key) if d == 1}
    before = np.array([prev[panel.key[i, 0]] for i in positive])
    require(
        np.array_equal(panel.key[positive, 2] - 1, panel.key[before, 2])
        and not full[before].any()
        and len(negative) > 0,
        "Invalid neighboring frames",
    )
    grid = np.flatnonzero(panel.key[:, 4] >= 0)
    late = np.flatnonzero(panel.key[:, 5] >= 2)
    if schedule:
        pairs = rng.integers(len(positive), size=(count, batch // 8))
        return np.column_stack([positive[pairs], before[pairs], rng.choice(grid, (count, 3 * batch // 4))])
    pairs = rng.integers(len(positive), size=(count, batch // 4))
    return np.column_stack(
        [
            positive[pairs],
            before[pairs],
            rng.choice(negative, (count, batch // 8)),
            rng.choice(late, (count, batch // 8)),
            rng.choice(grid, (count, batch // 4)),
        ]
    )


def batch_targets(panel, device, current_only=False):
    expected = constraint_mask().numpy()[panel.heads] & (panel.y >= 0)[..., None]
    require(np.array_equal(expected, np.isfinite(panel.margin)), "Physical rule does not match the task")
    scale = torch.tensor(SCALES, device=device)
    signed = torch.as_tensor(panel.margin, device=device)
    x = panel.pixels[:, 1:2].copy() if current_only else panel.pixels
    pixels = torch.as_tensor(x, device=device)
    return SimpleNamespace(
        pix=pixels.expand(-1, 2, -1, -1, -1) if current_only else pixels,
        y=torch.as_tensor(panel.y, device=device, dtype=torch.float32),
        head=torch.as_tensor(panel.heads, device=device),
        boxes=torch.as_tensor(panel.boxes, device=device),
        geometry=torch.asinh(signed / scale).clamp(-3, 3),
    )


def augment(x, pairs):
    """Identical affine and color nuisance draws for neighboring decisions."""
    n = len(x)
    params = torch.rand(n, 8, device=x.device) - 0.5
    params[pairs : 2 * pairs] = params[:pairs]
    v = x * (1.0 + params[:, :1, None, None] * 0.16)
    color = params[:, 1:4, None, None] * 0.10
    v = v + F.pad(color, (0, 0, 0, 0, 0, x.shape[1] - 3))
    z = 1.0 + params[:, 4] * 0.07
    s = params[:, 5] * 0.04
    a = torch.stack((z, s, params[:, 6] * 0.07, -s, z, params[:, 7] * 0.07), 1).view(-1, 2, 3)
    grid = F.affine_grid(a, v.shape, align_corners=False)
    y = F.grid_sample(v, grid, padding_mode="border", align_corners=False)
    return y.contiguous(memory_format=torch.channels_last), a


def spatial_loss(maps, boxes, affine):
    # Sample target distributions at the source positions of the augmented grid.
    size = boxes[..., 2:] - boxes[..., :2]
    use = (size > 0).all(-1)
    size = size.nan_to_num().clamp(0.04, 0.55)
    center = (boxes[..., 2:] + boxes[..., :2]).nan_to_num() * 0.5
    grid = F.affine_grid(affine, (len(maps), 1, 16, 16), align_corners=False)
    grid = (grid.flatten(1, 2) + 1.0) * 0.5
    delta = (grid[:, None, None] - center[..., None, :]) / (size[..., None, :] * 0.28 + 0.022)
    target = (-0.5 * delta.square().sum(-1)).softmax(-1)
    cost = F.kl_div(maps.log_softmax(-1), target, reduction="none").sum(-1)
    return (cost * use).sum() / use.float().sum().clamp_min(1)


def objective(out, data, ix, spec, affine, physical_weight, spatial_weight):
    labels = data.y[ix]
    valid = labels >= 0
    truth = labels.clamp_min(0)
    score = out["score"]
    k = len(ix) // 4
    binary = F.binary_cross_entropy_with_logits(score, truth, reduction="none")
    per = (valid * binary).sum(1) / valid.sum(1).clamp_min(1)
    # The near-boundary condition can be masked by an easy, already true item.
    all_score = score.masked_fill(~valid, 1e4).amin(-1)
    full = (labels != 0).all(1).float()
    loss = 0.6 * per.mean() + 0.4 * F.binary_cross_entropy_with_logits(all_score, full)
    if spec.rank:
        loss = loss + spec.rank * F.softplus(1.5 - all_score[:k] + all_score[k : 2 * k]).mean()
    if spec.physical and physical_weight:
        target = data.geometry[ix]
        mask = torch.isfinite(target)
        error = F.smooth_l1_loss(out["geometry"], target.nan_to_num(), reduction="none", beta=0.35)
        loss = (
            loss
            + physical_weight * ((mask * error).sum(-1) / mask.sum(-1).clamp_min(1)).sum() / valid.sum()
        )
    if spec.spatial and spatial_weight:
        loss = loss + spatial_weight * spatial_loss(out["maps"], data.boxes[ix], affine)
    return loss


@torch.inference_mode()
def predict(net, panel, device, batch=128):
    net.eval()
    logits = []
    for i in range(0, len(panel.y), batch):
        sl = slice(i, i + batch)
        pix = torch.as_tensor(panel.pixels[sl], device=device)
        ids = torch.as_tensor(panel.heads[sl], device=device)
        x = channels(pix, net.spec.history)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            out = net(x, ids)
        logits.append(out["score"].cpu().numpy())
    score = np.concatenate(logits).astype(float)
    require(np.isfinite(score).all(), "Nonfinite score")
    return score


def save_scores(path, panel, score):
    require(not path.exists(), "Would replace existing scores")
    np.savez_compressed(path, key=panel.key, truth=panel.y, score=score, inputs=panel.digest)


def train_one(args, train, data, dev, arm, seed):
    spec = ARMS[arm]
    directory = args.out / f"{arm}-{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    net = Visual(spec)
    if args.warm:
        net.initialize(args.warm)
    net = net.to(device="cuda", memory_format=torch.channels_last)
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.015, fused=True)
    require(not args.schedule or not spec.rank, "The schedule sampler does not support ranking")
    ids = torch.as_tensor(draws(train, seed, args.steps, args.batch, args.schedule), device="cuda")
    start = time.monotonic()
    layers = [
        (a, b)
        for a, b in zip(avg.state_dict().values(), net.state_dict().values(), strict=True)
        if torch.is_floating_point(a)
    ]
    log = []
    accum = []
    for i in range(args.steps):
        progress = i / args.steps
        phase = max(0.0, (progress - 0.06) / 0.94)
        lr = (
            args.lr
            * min(1.0, (i + 1) / (0.06 * args.steps))
            * (0.05 + 0.95 * math.cos(phase * math.pi / 2) ** 2)
        )
        optimizer.param_groups[0]["lr"] = lr
        ix = ids[i]
        x = channels(data.pix[ix], spec.history)
        x, a = augment(x, len(ix) // (8 if args.schedule else 4))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x, data.head[ix])
        loss = objective(out, data, ix, spec, a, args.physical_weight, args.spatial_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_([a for a, _ in layers], [b for _, b in layers], max(0.025, 1 / (i + 1)))
        accum.append(loss.detach())
        if (i + 1) % 250 == 0 or i + 1 in (1, args.steps):
            mean = torch.stack(accum).mean().item()
            accum.clear()
            require(math.isfinite(mean), "Nonfinite loss")
            elapsed = round(time.monotonic() - start, 2)
            print(arm, seed, i + 1, round(mean, 4), elapsed, flush=True)
            log.append([i + 1, mean, elapsed])
    torch.save(dict(weights=avg.state_dict(), spec=asdict(spec)), directory / "reader.pt")
    scores = predict(avg, dev, "cuda")
    save_scores(directory / "dev.npz", dev, scores)
    save(
        directory / "training.json",
        dict(
            arm=arm,
            spec=asdict(spec),
            schedule=args.schedule,
            side=args.side,
            seed=seed,
            batch=args.batch,
            steps=args.steps,
            lr=args.lr,
            physical_weight=args.physical_weight,
            spatial_weight=args.spatial_weight,
            train_digest=train.digest,
            dev_digest=dev.digest,
            initial=V23 if args.warm else None,
            train_rows=len(train.key),
            train_cases=int(len(np.unique(train.key[:, 0]))),
            weight=digest(directory / "reader.pt"),
            log=log,
            torch=str(torch.__version__),
            code={
                s: digest(Path(__file__).with_name(s + ".py"))
                for s in ("samples", "reader", "targets", "learn")
            },
        ),
    )


def main(args):
    audit = load(args.audit)
    require(
        audit["manifest"] == digest(args.manifest / "index.json") and not any(audit["overlaps"].values()),
        "Physical or pixel overlap",
    )
    require(torch.cuda.is_bf16_supported(), "This comparison needs bf16 CUDA support")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.44)
    limit = 90 if args.smoke else None
    if args.side != 128:
        require(not any(ARMS[arm].history for arm in args.arms), "224 is a single-image control")
    train = samples(args.manifest, args.geometry, "train", side=args.side, limit=limit)
    dev = samples(args.manifest, args.geometry, "dev", side=args.side, limit=limit)
    print("samples", len(train.key), len(dev.key), flush=True)
    data = batch_targets(train, "cuda", current_only=args.side != 128)
    del train.pixels
    args.out.mkdir(exist_ok=True, parents=True)
    if args.warm and args.side == 128 and not (args.out / "v23-dev.npz").exists():
        net = Visual(ARMS["rgb"])
        net.initialize(args.warm)
        prior = predict(net.cuda().to(memory_format=torch.channels_last), dev, "cuda")
        save_scores(
            args.out / "v23-dev.npz", dev, np.clip(prior, -10.0, 10.0) - np.array(V23_CUTS)[dev.heads]
        )
        del net
    for seed in args.seeds:
        for arm in args.arms:
            train_one(args, train, data, dev, arm, seed)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "geometry", "out", "audit"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--warm", type=Path, help="Optional original v23.pt. Omit for random initialization.")
    cli.add_argument(
        "--arms", nargs="+", choices=list(ARMS), default=[k for k in ARMS if not k.startswith("direct")]
    )
    cli.add_argument("--schedule", action="store_true", help="Use 75 percent scheduled queries")
    cli.add_argument("--side", type=int, choices=(128, 224), default=128)
    cli.add_argument("--seeds", nargs="+", type=int, default=[20261220])
    cli.add_argument("--physical-weight", type=float, default=0.5)
    cli.add_argument("--spatial-weight", type=float, default=0.12)
    cli.add_argument("--steps", type=int, default=2000)
    cli.add_argument("--batch", type=int, default=96)
    cli.add_argument("--lr", type=float, default=0.0006)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
