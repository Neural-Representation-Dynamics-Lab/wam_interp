"""Hash both resolutions of the matched observations and compare with prior fit images."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cohorts import digest, load, require, save, verify
from samples import frames_for, image


def signatures(args):
    row, path = args
    meta, pred, _, frames, history = frames_for(path, row, ("real",))
    stop = len(pred) - 1
    # Compare exposure sets. A scheduled and terminal image at the same time
    # may be identical. The inference loader separately checks such cases.
    raw = list(frames["real"][:, 1:].ravel()) + [history[t] for t in range(stop - 8, stop + 1)]
    ref = [frames["real"][0, 0], history[stop - 8], history[stop - 4]]

    def signature(bytestring, side):
        return hashlib.sha256(memoryview(image(bytestring, meta["camera"], side))).digest()

    return (
        {side: {signature(b, side) for b in raw} for side in (128, 224)},
        {signature(b, 128) for b in ref},
    )


def audit(manifest, prior):
    original = set()
    receipts = {}
    if prior:
        for name in ("fit-sha", "aux-pose-sha", "aux-event-sha"):
            file = prior / (name + ".npy")
            a = np.load(file, allow_pickle=False)
            require(a.dtype.itemsize == 32 and a.ndim == 1, "Expected SHA256 rows")
            original.update(bytes(v) for v in a.view("V32"))
            receipts[name] = digest(file)
    index = load(manifest / "index.json")
    verify(index)
    roots = load(manifest / "roots.json")
    banks = {}
    result = {}
    for split in ("train", "dev", "test", "prospective"):
        req = [(r, Path(roots[r["panel"]]) / "runs" / r["case"]) for r in index if r["split"] == split]
        if not req:
            continue
        pool = {128: set(), 224: set()}
        extra = set()
        with ThreadPoolExecutor(max_workers=6) as workers:
            for images, reference in workers.map(signatures, req):
                for side, target in pool.items():
                    target.update(images[side])
                extra.update(reference)
        info = dict(
            episodes=len(req),
            unique={str(k): len(v) for k, v in pool.items()},
            prior_image_overlap=len(original & (pool[128] | extra)) if prior else None,
            cross_split={s: {str(k): len(other[k] & pool[k]) for k in pool} for s, other in banks.items()},
        )
        result[split] = info
        banks[split] = pool
        print(split, info, flush=True)
    return dict(
        splits=result,
        original_images=len(original),
        files=receipts,
        manifest=digest(manifest / "index.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prior", type=Path)
    args = p.parse_args()
    result = audit(args.manifest, args.prior)
    save(args.out, result)
    for name, row in result["splits"].items():
        require(
            all(not any(v.values()) for v in row["cross_split"].values()), "Repeated input across splits"
        )
        if args.prior and name != "train":
            require(row["prior_image_overlap"] == 0, "Repeated image from the warm-start archive")
