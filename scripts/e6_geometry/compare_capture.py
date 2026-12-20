"""Compare two locally trusted captures of the first prospective assignment per condition."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cohorts import POLICIES, SUITES, digest, load, require, save

META = (
    "model",
    "base",
    "slot",
    "init_id",
    "effective_seed",
    "rep",
    "task_id",
    "initial_hash",
    "instruction",
    "replan_steps",
    "action_horizon",
)
SERIES = (
    "action",
    "sim_state",
    "obj_pos",
    "pred",
    "t0",
    "imag_t",
    "vseed",
    "aseed",
    "real_jpg",
    "rt_jpg",
    "imag_jpg",
)
EXTRA = ("t", "front")


def inputs(folder):
    require((folder / "DONE").is_file(), "Incomplete capture")
    doc = load(folder / "check.json")
    files = doc["sha256"]
    [name] = [k for k in files if k.startswith("episodes/") and k.endswith(".npz")]
    require(Path(name).parent == Path("episodes") and "observed.npz" in files, "Archive layout")
    paths = [folder / name, folder / "observed.npz"]
    for f in paths:
        require(digest(f) == files[f.relative_to(folder).as_posix()], "Changed archive")
    return doc["meta"], paths


def same(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.dtype.hasobject:
        require(all(isinstance(s, bytes) for a in (x, y) for s in a.ravel()), "Expected encoded JPEGs")
        return np.array_equal(x, y)
    return x.tobytes() == y.tobytes()


def compare(reference, other):
    meta, old = inputs(reference)
    copy, new = inputs(other)
    require(all(meta[k] == copy[k] for k in META), "Different assignment")
    require(
        meta["base"] == meta["slot"] == 0 and meta["effective_seed"] == 600000 and meta["rep"] == 5,
        "Unexpected sample",
    )
    tests = {"outcome": bool(meta["success"]) == bool(copy["success"])}
    for a, b, keys in zip(old, new, (SERIES, EXTRA), strict=True):
        with np.load(a, allow_pickle=True) as left, np.load(b, allow_pickle=True) as right:
            for field in keys:
                tests[field] = bool(same(left[field], right[field]))
    tests["all"] = all(tests.values())
    return tests


def report(reference, other):
    require(reference.resolve() != other.resolve(), "Point to two different captures")
    totals, by_model = {}, {}
    for policy in POLICIES:
        exact = 0
        for suite in SUITES:
            key = Path("runs") / policy / suite / "5/t00s0"
            require(not (reference / key).samefile(other / key), "Reused capture")
            result = compare(reference / key, other / key)
            exact += int(result["all"])
            for k, v in result.items():
                totals[k] = totals.get(k, 0) + int(v)
        by_model[policy] = exact
    return dict(cases=len(POLICIES) * len(SUITES), by_policy=by_model, exact=totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "other", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    data = report(args.reference, args.other)
    save(args.output, data)
    print(data)
