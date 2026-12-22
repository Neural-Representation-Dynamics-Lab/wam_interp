"""Read every GR3 arm from its saved margins (CPU): per-frame and one-switch (G5) answers, calibration and a can't-tell
band, switch timing, per question type and per policy. Writes OUT.json.

    python scripts/gr3/read.py --data FRAMES --out OUT.json RUN_DIR...
"""
import argparse
import json
from pathlib import Path

import numpy as np

from gr3 import calib, data, metrics, temporal


def arm(rs_by_name, run):
    z = np.load(run / "scores.npz", allow_pickle=True)
    rs = [rs_by_name[n] for n in z["rollouts"]]
    ex = {k: z[f"ex_{k}"] for k in "riuyh"}
    m = z["margin"]
    pairs = data.transitions(rs)
    fold = np.array([rs[k].state == 4 for k in ex["r"]]).astype(int)
    q = np.array([rs[k].questions[u] for k, u in zip(ex["r"], ex["u"])])
    mq = calib.qthresh(m, ex["y"], q, fold)
    out = {}
    for name, yes in (("frame", m > 0), ("one_switch", temporal.decode(ex, m)),
                      ("qthresh", mq > 0), ("qthresh_one_switch", temporal.decode(ex, mq))):
        s = metrics.summary(rs, ex, yes, pairs)
        tr = s.pop("transition")
        out[name] = {**s, "transition": {k: v for k, v in tr.items() if k != "rows"},
                     "transition_by_policy": {p: sum(r["at"] and not r["before"] for r in tr["rows"] if r["policy"] == p)
                                              for p in sorted({r["policy"] for r in tr["rows"]})},
                     "n_by_policy": {p: sum(r["policy"] == p for r in tr["rows"]) for p in sorted({r["policy"] for r in tr["rows"]})},
                     "timing": calib.timing(rs, ex, yes)}
    out["calibration"] = calib.report(m, ex["y"], fold)
    if "corr2_y" in z.files:
        y = z["corr2_y"]
        out["corr2"] = {s: metrics.ba(y, z[f"corr2_{s}"] > 0) for s in ("real", "rt", "imag")}
        out["corr2"]["n"] = int(len(y))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("runs", type=Path, nargs="+")
    a = ap.parse_args()
    rs = {r.name: r for r in data.load_dir(a.data) if r.split == "test"}
    res = {r.name: arm(rs, r) for r in a.runs}
    a.out.write_text(json.dumps(res, indent=1, default=float))
    for n, r in res.items():
        for k in ("frame", "one_switch", "qthresh", "qthresh_one_switch"):
            t = r[k]["transition"]
            print(f"{n:14s} {k:10s} both {t['both_correct']:3d}/{t['n']} early {t['complete_one_before']:3d} "
                  f"BA {r[k]['ba_all']:.3f} near-neg Yes {r[k]['near_neg_yes']:.2f} F1 {r[k]['change']['f1']:.3f} "
                  f"timing<=3 {r[k]['timing']['reader']['within_3']:.2f}")
        print(f"{'':14s} calib {r['calibration']}  corr2 {r.get('corr2')}")


if __name__ == "__main__":
    main()
