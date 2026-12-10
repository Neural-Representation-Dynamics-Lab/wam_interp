"""X1 code equivalence (2026-11-25): the t8-s0 unit from the rerun (17566, code changed after X1 started) vs the same
unit in the original X1 job (17450). Both on GB10. Rule set before the comparison: every shared float array within
max |diff| <= 1e-3, and the same keys; else tasks 8-9 stay out of the primary.

    python x1_equiv.py <out json> <unused> <unused> <17450 dir> <17566 dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

out, a, b = Path(sys.argv[1]), Path(sys.argv[4]), Path(sys.argv[5])
name = "arrays/libero_goal-t8-s0__a1__content.npz"
x, y = np.load(a / name), np.load(b / name)
keys = sorted(set(x.files) & set(y.files))
diff = {}
for k in keys:
    if x[k].dtype.kind != "f":
        diff[k] = float(np.array_equal(x[k], y[k]) is False)
        continue
    diff[k] = float(np.abs(x[k].astype(np.float64) - y[k].astype(np.float64)).max()) if x[k].shape == y[k].shape else float("inf")
worst = max(diff, key=diff.get)
res = {"only_17450": sorted(set(x.files) - set(y.files)), "only_17566": sorted(set(y.files) - set(x.files)),
       "n_keys": len(keys), "max_abs_diff": diff, "worst": [worst, diff[worst]],
       "equivalent": not (set(x.files) ^ set(y.files)) and diff[worst] <= 1e-3}
out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("only_17450", "only_17566", "n_keys", "worst", "equivalent")}))
