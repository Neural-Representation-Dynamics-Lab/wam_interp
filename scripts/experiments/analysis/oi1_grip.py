"""OI1b (2026-11-25, POST HOC after OI1 found 73% of the squared change in the gripper): when the native future is
replaced by the model's own imagination, does the robot close the gripper earlier or later? X1 arrays, 40 scenes.

Gripper closed = decoded command dim 6 > 0 (as grip_analysis.py). Per scene and cell: steps whose open / closed
state differs from native; for scenes where native starts open and closes inside the chunk, switch(cell) -
switch(native) (negative = earlier), NaN when the cell never closes. Bootstrap over scenes. A lead, not a finding.

    python oi1_grip.py <out json> <n_boot> <unused> <X1 merged dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

CELLS = ["video_seed_floor", "p1__gen__s0.5__contentB__encB", "p1__gen__s0.1__contentB__encB",
         "p1__x0__s0.5__contentB__encB", "p1__real__s0.5__contentB__encB", "p1__real__s1__contentB__encB"]


def closed(c):
    return np.asarray(c)[:, 6] > 0


def switch(c):
    idx = np.flatnonzero(closed(c))
    return float(idx[0]) if len(idx) else float("nan")


def ci(v, nb, rng):
    v = v[np.isfinite(v)]
    reps = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(nb)]
    return {"mean": float(v.mean()), "ci95": np.percentile(reps, [2.5, 97.5]).tolist(), "n": int(len(v))}


def main():
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[4]
    rng = np.random.default_rng(0)
    data = {}
    for f in sorted(Path(run, "arrays").glob("*__content.npz")):
        with np.load(f) as z:
            data[f.name.split("__")[0]] = {k: z[k].astype(np.float64) for k in ["native_b"] + CELLS}
    nat = {s: d["native_b"] for s, d in data.items()}
    closes = [s for s, b in nat.items() if not closed(b)[0] and np.isfinite(switch(b))]
    res = {"n_scenes": len(data), "native_starts_closed": int(sum(closed(b)[0] for b in nat.values())),
           "native_closes_in_chunk": len(closes), "cells": {}}
    for c in CELLS:
        flips = np.array([float(np.sum(closed(d[c]) != closed(d["native_b"]))) for d in data.values()])
        shift = np.array([switch(data[s][c]) - switch(nat[s]) for s in closes])
        never = int(np.sum(~np.isfinite(shift)))
        extra = int(sum(1 for s, d in data.items() if s not in closes and not closed(nat[s]).any() and closed(d[c]).any()))
        res["cells"][c] = {"steps_differing": ci(flips, nb, rng), "switch_shift": ci(shift, nb, rng) if len(closes) else None,
                           "never_closes_when_native_does": never, "closes_when_native_never": extra,
                           "shift_hist": {str(int(k)): int(n) for k, n in zip(*np.unique(shift[np.isfinite(shift)], return_counts=True))}}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("n_scenes", "native_starts_closed", "native_closes_in_chunk")}))
    for c, r in res["cells"].items():
        print(c, "differ", round(r["steps_differing"]["mean"], 2), [round(x, 2) for x in r["steps_differing"]["ci95"]],
              "shift", r["switch_shift"] and (round(r["switch_shift"]["mean"], 2), [round(x, 2) for x in r["switch_shift"]["ci95"]]),
              "never", r["never_closes_when_native_does"], "extra", r["closes_when_native_never"], r["shift_hist"])


if __name__ == "__main__":
    main()
