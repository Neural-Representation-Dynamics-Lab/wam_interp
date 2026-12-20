"""Can the spatial and physical heads actually read their intended quantities?

Score only on real images. Geometry is a training target and an evaluation key.
The image reader never receives simulator coordinates, masks or physical state.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cohorts import digest, load, require
from reader import channels, coordinates
from samples import HEADS
from targets import CHANNELS, SCALES

PROBES = {
    "matched/both",
    "matched/history",
    "matched/crop",
    "matched/physical",
    "noaux/both",
    "rule/direct",
}


def centers(boxes):
    valid = (boxes[..., 2:] > boxes[..., :2]).all(-1)
    return np.where(valid[..., None], (boxes[..., 2:] + boxes[..., :2]) * 0.5, np.nan)


def physical(values):
    return np.arcsinh(values / np.asarray(SCALES)).clip(-3.0, 3.0)


def stack(a, b):
    return np.concatenate([a.reshape(len(b), 2, -1), b], axis=-1)


def training_reference(manifest, geometry):
    """A strong scene prior for the absolute-error comparison. No test pixels are needed."""
    roots = load(manifest / "roots.json")
    bank = [[] for _ in range(17)]
    for case, r in enumerate(load(manifest / "index.json")):
        if r["split"] != "train":
            continue
        folder = Path(roots[r["panel"]]) / "runs" / r["case"]
        with np.load(folder / r["archive"], allow_pickle=False) as z:
            t = z["imag_t"][:, 0] + 8
        with np.load(geometry / f"{case:05d}.npz", allow_pickle=False) as z:
            require(str(z["check"]) == r["check"], "Unexpected training geometry")
            ix = np.searchsorted(z["t"], t)
            require(np.array_equal(z["t"][ix], t), "Missing training frames")
            a = stack(centers(z["boxes"][ix]), physical(z["margins"][ix]))
            for j, head in enumerate(HEADS[r["task"]]):
                bank[head].append(a[:, j])
    output = []
    for seq in bank:
        v = np.concatenate(seq)
        # Nulls are absent constraints, not zero margins.
        output.append([float(np.median(q[np.isfinite(q)])) if np.isfinite(q).any() else None for q in v.T])
    return output


@torch.inference_mode()
def measure(net, panel, name, folder):
    group = name.rsplit("-", 1)[0]
    if group not in PROBES:
        return None
    ids = np.flatnonzero(panel.key[:, 3] == 0)
    grid = coordinates(16).flatten(0, 1).cuda()
    chunks = []
    for i in range(0, len(ids), 128):
        ix = ids[i : i + 128]
        x = channels(torch.as_tensor(panel.pixels[ix], device="cuda"), net.spec.history)
        h = torch.as_tensor(panel.heads[ix], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x, h)
        shape = (len(ix), 2)
        pred = np.full((*shape, 4 + len(CHANNELS)), np.nan, np.float32)
        if net.spec.spatial:
            pred[:, :, :4] = (out["maps"].softmax(-1) @ grid).flatten(2).cpu().numpy()
            require(np.isfinite(pred[:, :, :4]).all(), "Non-finite spatial output")
        if net.spec.physical and not name.startswith("noaux/"):
            pred[:, :, 4:] = out["geometry"].cpu().numpy()
            require(np.isfinite(pred[:, :, 4:]).all(), "Non-finite physical output")
        chunks.append(pred)
    path = folder / (name + ".aux.npz")
    np.savez_compressed(path, values=np.concatenate(chunks), rows=ids)
    return digest(path)


def stats(x):
    require(np.isfinite(x).all(), "Invalid error distribution")
    return dict(n=int(x.size), absolute_sum=float(np.abs(x).sum()))


def totals(actual, values):
    table = {}
    for k, name in enumerate(("object", "destination")):
        sl = slice(2 * k, 2 * k + 2)
        p = values[..., sl]
        if not np.isfinite(p).any():
            continue
        a = actual[..., sl]
        used = np.isfinite(a).all(-1)
        # Average absolute error along one axis, in 128x128 display pixels.
        table[name] = stats(128.0 * (a - p)[used])
    for i, name in enumerate(CHANNELS):
        p = values[..., 4 + i]
        if not np.isfinite(p).any():
            continue
        a = actual[..., 4 + i]
        used = np.isfinite(a)
        require(np.isfinite(p[used]).all(), "Missing predictions")
        if name == "contact":
            table[name] = stats((a[used] > 0) != (p[used] > 0))
        else:
            # Physical units, after applying the same finite target range to both.
            table[name] = stats((np.sinh(a[used]) - np.sinh(p[used].clip(-3.0, 3.0))) * SCALES[i])
    return table


def localization(panel, actual, models, use, scheduled, scores):
    """Does a precise box center coincide with a correct first-success judgment?"""
    from decision import level
    from outcomes import DRAWS, RESAMPLE_SEED

    positions = np.searchsorted(use, np.c_[panel.before, panel.end][panel.success])
    unit = panel.y[panel.before][panel.success] == 0
    require(unit.any(1).all(), "Missing change at the crossing")
    outputs = {}
    for model, reader in (
        ("matched/both", "both"),
        ("matched/history", "history"),
        ("noaux/both", "noaux_both"),
        ("rule/direct", "rule_direct"),
    ):
        if model not in models:
            continue
        err = np.abs(actual[positions, :, :2] - models[model][positions, :, :2]) * 128.0
        valid = np.isfinite(err) & unit[:, None, :, None]
        all_seen = valid.sum((1, 2, 3)) == 4 * unit.sum(1)
        mae = np.where(valid, err, 0.0).sum((1, 2, 3)) / (4 * unit.sum(1))
        answers = level(scores[reader], panel.y >= 0) > 0
        correct = (~answers[panel.before] & answers[panel.end])[panel.success]
        output = {}
        for name, sel in (
            ("at_most_2", all_seen & (mae <= 2.0)),
            ("2_to_4", all_seen & (mae > 2.0) & (mae <= 4.0)),
            ("above_4", all_seen & (mae > 4.0)),
            ("missing", ~all_seen),
        ):
            output[name] = [int((sel & correct).sum()), int(sel.sum())]
        outputs[model] = output
    methods = [
        k for k in ("question_median", "noaux/both", "matched/both", "matched/history") if k in models
    ]
    blocks = []
    for task in range(10):
        groups = []
        for state in np.unique(panel.start[panel.task == task]):
            chosen = scheduled & (panel.start[panel.episode[use]] == state)
            a = actual[chosen, :, :2]
            ok = np.isfinite(a)
            sums = [float(np.abs((a - models[key][chosen, :, :2])[ok] * 128.0).sum()) for key in methods]
            groups.append([int(ok.sum()), *sums])
        blocks.append(groups)
    intervals = {}
    b = np.asarray(blocks)
    width = b.shape[1]
    draw = np.random.default_rng(RESAMPLE_SEED).integers(width, size=(DRAWS, 10, width))
    boot = b[np.arange(10)[None, :, None], draw].sum((1, 2))
    for key in methods:
        if key == "matched/both" or "matched/both" not in methods:
            continue
        delta = boot[:, 1 + methods.index("matched/both")] - boot[:, 1 + methods.index(key)]
        intervals[key] = np.quantile(delta / boot[:, 0], [0.025, 0.975]).tolist()
    return dict(bins=outputs, methods=methods, blocks=blocks, ci95=intervals)


def summarize(panel, geometry, reference, folder, receipt, scores):
    use = np.flatnonzero(panel.real)
    steps = panel.key[use, 2]
    actual = None
    for case in panel.ids:
        take = panel.key[use, 0] == case
        with np.load(geometry / f"{case:05d}.npz", allow_pickle=False) as z:
            ix = np.searchsorted(z["t"], steps[take])
            require(np.array_equal(z["t"][ix], steps[take]), "Wrong measurement clock")
            values = stack(centers(z["boxes"][ix]), physical(z["margins"][ix]))
            if actual is None:
                actual = np.full((len(use), 2, values.shape[-1]), np.nan)
            actual[take] = values
    buckets = {}
    for name, proof in receipt["scores"].items():
        if not proof.get("aux"):
            continue
        path = folder / (name + ".aux.npz")
        require(proof["aux"] == digest(path), "Spatial outputs changed")
        with np.load(path, allow_pickle=False) as z:
            require(np.array_equal(z["rows"], use), "Unaligned auxiliary outputs")
            buckets.setdefault(name.rsplit("-", 1)[0], []).append(z["values"].astype(float))
    require(all(len(v) == 3 for v in buckets.values()), "Incomplete probe group")
    models = {key: np.mean(v, axis=0) for key, v in buckets.items()}
    models["question_median"] = np.asarray(reference, float)[panel.heads[use]]
    scheduled = panel.key[use, 4] >= 0
    near = np.isin(panel.key[use, 5], [0, 1]) & panel.success[panel.episode[use]]
    sets = {"grid": scheduled, "crossing": near}
    for suite in ("idb", "ood"):
        sets[suite] = scheduled & (panel.suite[panel.episode[use]] == suite)
    summary = {
        key: {name: totals(actual[subset], pred[subset]) for name, pred in models.items()}
        for key, subset in sets.items()
    }
    return summary, localization(panel, actual, models, use, scheduled, scores)
