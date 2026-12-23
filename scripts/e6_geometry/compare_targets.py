"""Validate two extractions on the same index. Compare arrays including missing-value locations."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cohorts import digest, load, require, save, verify


def compare(manifest, left, right):
    rows = load(manifest / "index.json")
    support = verify(rows)
    require(left.resolve() != right.resolve(), "Expected an independent extraction")
    require(digest(manifest / "index.json") == load(manifest / "support.json")["index"], "Index changed")
    counted = Counter()
    matched = 0
    fields = ("check", "t", "components", "labels", "boxes", "margins", "max_error")
    old, new = set(), set()
    for i, row in enumerate(rows):
        name = f"{i:05d}.npz"
        require(not (left / name).samefile(right / name), "Reused file")
        with np.load(left / name, allow_pickle=False) as a, np.load(right / name, allow_pickle=False) as b:
            require(str(a["check"]) == row["check"], "Wrong archive")
            old.add((str(a["source"]), str(a["teacher"])))
            new.add((str(b["source"]), str(b["teacher"])))
            for k in fields:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{i} {k}", strict=True)
            counted[row["split"]] += 1
            matched += len(b["t"])
    require(all(counted[k] == v["episodes"] for k, v in support.items()), "Missing episode")
    return dict(
        checked=dict(counted),
        instants=matched,
        fields=list(fields),
        manifest=digest(manifest / "index.json"),
        original=sorted(old),
        replica=sorted(new),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "original", "replica", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    data = compare(args.manifest, args.original, args.replica)
    save(args.output, data)
    print(data["checked"], data["instants"], "aligned instants")
