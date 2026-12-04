"""X1-mid secondary (pre-registered 2026-11-25 before any X1-mid data): each X1 primary effect mid-episode (40-step
native advance, real + generated futures at sigma 0.5) minus at t = 0 (X1 merged run), independent scene bootstraps
with content_analysis.py's own estimator. SAME if the 95% CI of the difference lies inside +/-0.05 (X1's SESOI);
DIFFERENT if it excludes 0; else INCONCLUSIVE. The primaries themselves are the frozen content_analysis.py on X1-mid.

    python x1mid_compare.py <out json> <n_boot> <unused> <X1-mid dir> <X1 merged dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("content_analysis", Path(__file__).with_name("content_analysis.py"))
ca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ca)


def reps(run, nb, seed):
    units = ca.load(run)
    keys, num, den = ca.stats(units)
    eff = ca.effects(keys)
    idx = ca.boot_index(units, nb, seed)
    rep_num = np.stack([num[ix].sum(0) for ix in idx])
    rep_den = np.array([den[ix].sum() for ix in idx])
    return {k: (float(ca.effect_value(eff[k], num.sum(0), den.sum())), ca.effect_value(eff[k], rep_num, rep_den))
            for k in ca.PRIMARY}


def main():
    out, nb, mid, start = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
    m, s = reps(mid, nb, 0), reps(start, nb, 1)               # different seeds: independent bootstraps
    res = {}
    for k in ca.PRIMARY:
        lo, hi = np.percentile(m[k][1] - s[k][1], [2.5, 97.5]).tolist()
        call = "SAME" if -ca.SESOI < lo and hi < ca.SESOI else "DIFFERENT" if lo > 0 or hi < 0 else "INCONCLUSIVE"
        res["/".join(map(str, k))] = {"mid": m[k][0], "start": s[k][0], "diff": m[k][0] - s[k][0], "ci95": [lo, hi],
                                      "call": call}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
