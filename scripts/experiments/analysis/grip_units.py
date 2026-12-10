"""G2T-off follow-up (exploratory, post hoc 2026-11-25): per-scene switch steps for each k and sigma, to see whether the
k=10 delay is bimodal (some read, some missed) or a uniform shift.

    python grip_units.py <unused> <unused> <unused> <sweep out dir>
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def switch(c):
    idx = np.flatnonzero(np.asarray(c)[:, 6] > 0)
    return int(idx[0]) if len(idx) else None


run = Path(sys.argv[4])
files = sorted(Path(run, "arrays").glob("*__scripted.npz"))
with np.load(files[0]) as z:
    print("keys", sorted(z.files)[:40])
by = {}
for f in files:
    with np.load(f) as z:
        for k in z.files:
            if m := re.fullmatch(r"scripted__grip(\d+)__s([\d.]+)", k):
                by.setdefault((float(m.group(2)), int(m.group(1))), []).append(switch(z[k]))
        by.setdefault(("native", 0), []).append(switch(z["base"]))
for key in sorted(by, key=str):
    v = by[key]
    print(key, "hist", sorted(Counter(v).items(), key=lambda t: (t[0] is None, t[0] or 0)))
ks = sorted({k for s, k in by if s == 0.5})
for f in files:
    with np.load(f) as z:
        print("unit", f.name.split("__")[0], {k: switch(z[f"scripted__grip{k}__s0.5"]) for k in ks})
