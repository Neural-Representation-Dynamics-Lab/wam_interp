"""Endpoint-only replay of the E6.18 direct RGB rule.

The older three-network comparator holds the first saved frame, T-8 and T-4
fixed. That construction is only specified for T-1 and T. Do not synthesize
predictions at earlier scheduled points, or treat the first single-frame v23
component as this committee.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cohorts import digest, load, require
from decision import confusion, level
from reader import ARMS, V23, Visual, conv
from samples import frames_for, image

MEMBERS = {
    "v06": "e40e41c6db3d79f48510da874347f563d962076eb0bb8d043411ad029b7b63a3",
    "v23": V23,
    "v24": "6848d58db38ada8a8553e13a445ca9a6275de4441bf77d9cab33047275ef333d",
}
CUTS = np.array(
    [2.0, 1.625, 1.5, 1.75, 1.625, 1.75, 3.0, 0.75, 4.0, 2.125, 2.75, 0.625, 1.875, 2.0, 1.75, 1.375, 1.5]
)


def inputs(panel, manifest):
    roots = load(manifest / "roots.json")
    pairs = []
    last = np.flatnonzero(panel.key[:, 5] == 0)
    prev = np.flatnonzero(panel.key[:, 5] == 1)
    for i, j in zip(prev, last, strict=True):
        require(panel.key[i, 0] == panel.key[j, 0], "Wrong adjacent pair")
        row = panel.index[panel.key[i, 0]]
        folder = Path(roots[row["panel"]]) / "runs" / row["case"]
        meta, pred, _, groups, photos = frames_for(folder, row, ("real",))
        stop = len(pred) - 1

        def upright(raw, camera=meta["camera"]):
            return image(raw, camera)

        common = [upright(groups["real"][0, 0]), upright(photos[stop - 8]), upright(photos[stop - 4])]
        for k in (i, j):
            query = upright(photos[panel.key[k, 2]])
            require(np.array_equal(query, panel.pixels[k, 1]), "Different endpoint image")
            pairs.append(np.stack([*common, query]))
    return np.stack(pairs), np.stack([prev, last], 1).reshape(-1)


@torch.inference_mode()
def replay(panel, manifest, folder):
    images, indices = inputs(panel, manifest)
    average = []
    for name, h in MEMBERS.items():
        path = folder / (name + ".pt")
        require(digest(path) == h, "Unknown legacy checkpoint")
        net = Visual(ARMS["rgb"])
        if name == "v06":
            net.encoder[0] = conv(12, 40, 4, 2)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
        net.eval().to(device="cuda", memory_format=torch.channels_last)
        scores = []
        for i in range(0, len(images), 128):
            x = torch.as_tensor(images[i : i + 128], device="cuda").float() / 128.0 - 1.0
            cur = x[:, 3]
            if name == "v06":
                cur = torch.cat([cur, cur - x[:, 0], cur - x[:, 1], cur - x[:, 2]], dim=-1)
            heads = torch.as_tensor(panel.heads[indices[i : i + 128]], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = net(cur.permute(0, 3, 1, 2), heads)["score"]
            scores.append(y.cpu().numpy().astype(float))
        average.append(np.concatenate(scores).clip(-10, 10))
    unit = np.mean(average, axis=0) - CUTS[panel.heads[indices]]
    return indices, level(unit, panel.y[indices] >= 0)


def summarize(panel, folder, receipt):
    path = folder / "legacy.npz"
    require(digest(path) == receipt["scores"], "Legacy calls changed")
    with np.load(path, allow_pickle=False) as z:
        require(
            np.array_equal(z["ids"], panel.ids) and np.isfinite(z["scores"]).all(), "Legacy data mismatch"
        )
        prev, last = z["scores"].reshape(len(panel.ids), 2).T
    rows = {}
    for name, subset in panel.groups():
        success = subset & panel.success
        before, after = (prev > 0)[success], (last > 0)[success]
        pair = np.bincount(before.astype(int) * 2 + after, minlength=4).reshape(2, 2)
        rows[name] = dict(
            pair=pair.tolist(),
            terminal=confusion(panel.success[subset], last[subset] > 0),
            any_timeout=int(np.sum(subset & ~panel.success & ((prev > 0) | (last > 0)))),
            higher=int(np.sum(last[success] > prev[success])),
        )
    return rows
