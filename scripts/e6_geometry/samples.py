"""One sample per +8 decision, plus the last five instants of each execution.

Archived episode files contain object arrays of JPEG byte strings. Use only
locally trusted records. Check their receipts before loading an object array.
"""

from __future__ import annotations

import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from cohorts import digest, load, require, verify
from targets import CHANNELS

HEADS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10,), (11, 12), (0, 2), (13, 14), (15, 16))
STREAMS = ("real", "rt", "imag")


def image(raw, camera, side=128):
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    require(im.size == (camera["W"], camera["H"]), "Camera resolution mismatch")
    flip = camera["flip"]
    require(flip in ("vertical", "both", "horizontal", "none"), "Camera flip")
    if flip in ("vertical", "both"):
        im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if flip in ("horizontal", "both"):
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return np.asarray(im.resize((side, side), Image.Resampling.BICUBIC))


def frames_for(folder, row, streams):
    """Return JPEG bytes with distinct keys for independently encoded streams."""
    check = folder / "check.json"
    require(digest(check) == row["check"], "Capture receipt changed")
    for rel, h in load(check)["sha256"].items():
        require(digest(folder / rel) == h, "Archived capture changed")
    file = folder / row["archive"]
    meta = load(file.with_suffix(".json"))
    with np.load(file, allow_pickle=True) as z:
        times = z["imag_t"]
        ix = np.flatnonzero(np.isin(times[0] - times[0, 0], (0, 4, 8)))
        require(len(ix) == 3 and np.array_equal(times[:, ix], times[:, :1] + [0, 4, 8]), "Sampling clock")
        pred = z["pred"]
        stop = len(pred) - 1
        groups = {s: z[s + "_jpg"].reshape(times.shape)[:, ix] for s in streams}
    with np.load(folder / "observed.npz", allow_pickle=True) as z:
        history = dict(zip(z["t"], z["front"], strict=True))
    require(set(range(stop - 8, stop + 1)) <= history.keys(), "Missing ending history")
    return meta, pred, times[:, ix], groups, history


def case_data(args):
    case, row, roots, geometry, streams = args
    folder = Path(roots[row["panel"]]) / "runs" / row["case"]
    m, pred, times, groups, history = frames_for(folder, row, streams)
    with np.load(geometry / f"{case:05d}.npz") as z:
        require(str(z["check"]) == row["check"], "Different geometry source")
        time = z["t"]
        labels, margins, boxes = z["labels"], z["margins"], z["boxes"]
    stop = len(pred) - 1
    task = row["task"]
    require(task == m["base"] and margins.shape == (len(time), 2, len(CHANNELS)), "Label alignment")
    ids = np.asarray(list(HEADS[task]) + [0] * (2 - len(HEADS[task])), np.int64)
    idx = {int(t): j for j, t in enumerate(time)}
    unit_truth = np.c_[pred[:, :2].all(1), pred[:, 2]] if task == 8 else pred
    require(np.array_equal(unit_truth[time], labels[:, : unit_truth.shape[1]]), "Predicate mismatch")
    # Merge a scheduled photograph and a terminal photograph at the same
    # command only after checking that the input pixels are identical.
    snapshots = {}

    def record(s, step, a, b, chunk=-1, end=-1):
        key = (s, int(step))
        if key in snapshots:
            prev, cur, chunk, _ = snapshots[key]
            require(
                (prev == a and cur == b)
                or (
                    np.array_equal(image(prev, m["camera"]), image(a, m["camera"]))
                    and np.array_equal(image(cur, m["camera"]), image(b, m["camera"]))
                ),
                f"Inconsistent duplicate images at {case}/{step}",
            )
        snapshots[key] = (a, b, chunk, end)

    for c, (_, _, t) in enumerate(times):
        for stream, batch in groups.items():
            record(stream, t, batch[c, 1], batch[c, 2], chunk=c)
    for t in range(stop - 4, stop + 1):
        record("real", t, history[t - 4], history[t], end=stop - t)
    entries = []
    for (s, t), (prev, cur, chunk, end) in snapshots.items():
        j = idx[t]
        entries.append(
            (prev, cur, (case, task, t, STREAMS.index(s), chunk, end), ids, labels[j], margins[j], boxes[j])
        )
    return m["camera"], entries


def samples(root, geometry, split, streams=("real",), side=128, workers=6, limit=None):
    """No sampling condition is passed to the network. Origins are for scoring only."""
    require(
        streams[0] == "real" and (split != "train" or len(streams) == 1), "Train on real observations only"
    )
    roots = load(root / "roots.json")
    index = load(root / "index.json")
    require(digest(root / "index.json") == load(root / "support.json")["index"], "Index changed")
    verify(index)
    requests = [(i, r, roots, geometry, streams) for i, r in enumerate(index) if r["split"] == split]
    if limit and len(requests) > limit:
        requests = [requests[i] for i in np.linspace(0, len(requests) - 1, limit, dtype=int)]
    require(len(requests) > 0, "No eligible captures")

    def decode(args):
        cam, entries = case_data(args)
        pix = np.empty((len(entries), 2, side, side, 3), np.uint8)
        for i, entry in enumerate(entries):
            for j in (0, 1):
                pix[i, j] = image(entry[j], cam, side)
        return pix, [e[2:] for e in entries]

    table = []
    images = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pix, rows in pool.map(decode, requests):
            images.append(pix)
            table.extend(rows)
    key, heads, truth, margin, boxes = (np.stack(c) for c in zip(*table, strict=True))
    arranged = np.concatenate(images)
    del images
    require(np.count_nonzero(key[:, 5] == 0) == len(requests), "Lost episodes")
    return SimpleNamespace(
        pixels=arranged,
        key=key,
        task=key[:, 1],
        y=truth,
        margin=margin,
        boxes=boxes,
        heads=heads,
        index=index,
        split=split,
        digest=hashlib.sha256(key.tobytes() + truth.tobytes()).hexdigest(),
    )
