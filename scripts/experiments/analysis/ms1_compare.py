"""MS1 secondary (pre-registered 2026-11-25 before any MS1 data): slope of following imagined speed mid-episode
(after a 40-step native advance) minus at t = 0 (SP1, 17515), sigma 0.5, on the speeds that pass both runs' frozen
trackability gates. Independent bootstraps over each run's scenes. SAME: 95% CI of the difference inside +/-0.1;
DIFFERENT: CI excludes 0; else INCONCLUSIVE. Fewer than 30 MS1 scenes -> INCONCLUSIVE. Descriptive: MS1 slope by the
gripper command held in its scripted renders (closed +1 / open -1).

    python ms1_compare.py <out json> <n_boot> <unused> <MS1 dir> <SP1 dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("speed_analysis", Path(__file__).with_name("speed_analysis.py"))
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)
DELTA = 0.1


def held(run):
    """scene -> gripper command held in the scripted renders."""
    out = {}
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            g = {float(z[k][0, 6]) for k in z.files if k.startswith("target__scripted__p")}
        if len(g) != 1:
            raise ValueError(f"{f.name}: scripted renders hold different gripper commands {g}")
        out[f.name.split("__")[0]] = g.pop()
    return out


def boot(rows, nb, rng):
    scenes = sorted({r["scene"] for r in rows})
    return np.array([sa.slope(rows, rng.choice(scenes, len(scenes))) for _ in range(nb)]), len(scenes)


def main():
    out, nb, mid, start = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
    m, s = sa.load(mid, 0.5), sa.load(start, 0.5)
    gm, gs = sa.gate(m), sa.gate(s)
    kept = {d: sorted(set(gm[d]["kept"]) & set(gs[d]["kept"])) for d in sa.DIRS}
    m = [r for r in m if r["v"] in kept[r["d"]]]
    s = [r for r in s if r["v"] in kept[r["d"]]]
    rng = np.random.default_rng(0)
    bm, nm = boot(m, nb, rng)
    bs, ns = boot(s, nb, rng)
    est = sa.slope(m, sorted({r["scene"] for r in m})) - sa.slope(s, sorted({r["scene"] for r in s}))
    lo, hi = np.quantile(bm - bs, [0.025, 0.975]).tolist()
    call = ("INCONCLUSIVE" if nm < 30 else "SAME" if -DELTA < lo and hi < DELTA else "DIFFERENT"
            if lo > 0 or hi < 0 else "INCONCLUSIVE")
    grips = held(mid)
    split = {}
    for g in sorted(set(grips.values())):
        rows = [r for r in m if grips[r["scene"]] == g]
        b, n = boot(rows, nb, rng)
        split["closed" if g > 0 else "open"] = {"scenes": n, "slope": sa.slope(rows, sorted({r["scene"] for r in rows})),
                                                "ci95": np.quantile(b, [0.025, 0.975]).tolist()}
    res = {"kept_speeds": kept, "scenes": {"mid": nm, "start": ns}, "delta": {"est": est, "ci95": [lo, hi], "call": call},
           "slope_mid": float(np.mean(bm)), "slope_start": float(np.mean(bs)), "by_held_gripper": split}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
