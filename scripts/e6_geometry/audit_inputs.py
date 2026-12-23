"""Check each geometry shard, true-frame alignment, and image overlap before fitting."""

import argparse
from collections import Counter
import hashlib
import itertools
from pathlib import Path

import numpy as np

from cohorts import digest, load, save, verify, require
from samples import samples
from targets import CHANNELS


def validate(manifest, geometry):
    rows = load(manifest / "index.json")
    support = verify(rows)
    stats = Counter()
    signatures = set()
    seen = set()
    max_error = 0.0
    for i, r in enumerate(rows):
        with np.load(geometry / f"{i:05d}.npz", allow_pickle=False) as z:
            require(r["check"] == str(z["check"]), "Wrong geometry shard")
            signatures.add((str(z["source"]), str(z["teacher"])))
            n = len(z["t"])
            require((np.diff(z["t"]) > 0).all(), "Repeated command")
            stats["instants"] += n
            stats["components"] += int(z["components"])
            max_error = max(max_error, float(z["max_error"]))
            active = z["labels"] >= 0
            boxes = z["boxes"]
            require(boxes.shape == (n, 2, 2, 4), "Wrong bounding box shape")
            valid = np.isfinite(boxes).all(-1)
            require(np.array_equal(active, valid[:, :, 0]), "Object envelope missing")
            nonempty = (boxes[..., 2:] > boxes[..., :2]).all(-1)
            stats["projected_boxes"] += int(valid.sum())
            stats["outside_view"] += int((valid & ~nonempty).sum())
            m = z["margins"]
            for j in range(len(CHANNELS)):
                if np.isfinite(m[:, :, j]).any():
                    seen.add(j)
            require(np.array_equal(np.isfinite(m).any(-1), active), "Invalid supervision mask")
    require(
        len(signatures) == 1 and max_error < 1e-6 and len(seen) == len(CHANNELS),
        "Mixed versions or missing targets",
    )
    return dict(
        support=support,
        stats=dict(stats),
        max_position_error_m=max_error,
        source_hashes=sorted(signatures),
        manifest=digest(manifest / "index.json"),
    )


def pixels(manifest, geometry, splits):
    sets = {}
    support = {}
    for split in splits:
        panel = samples(manifest, geometry, split, workers=6)
        seen = set()
        for x in panel.pixels.reshape(-1, 128, 128, 3):
            seen.add(hashlib.sha256(memoryview(x)).digest())
        support[split] = dict(exposures=len(panel.pixels) * 2, unique=len(seen), queries=len(panel.y))
        print(split, support[split], flush=True)
        sets[split] = seen
        del panel
    return dict(
        coverage=support,
        overlaps={a + "_" + b: len(sets[a] & sets[b]) for a, b in itertools.combinations(splits, 2)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("geometry", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = validate(args.manifest, args.geometry)
    print(result, flush=True)
    result.update(pixels(args.manifest, args.geometry, list(result["support"])))
    print(result["overlaps"])
    save(args.output, result)
