"""OI1 (2026-11-25, pre-registered before any distance was computed; X1's on-axis toward values were already seen):
does the action expert act as it does natively when its native one-pass future (sigma 1, no picture) is replaced by
its own denoised imagination of the told task? X1 arrays, 40 scenes, told B, action text B.

Per scene: d_X = ||X - native_b||_F over the 32 x 7 normalized chunk; floor d_F = ||native B at another video seed -
native_b||_F. Primary: excess = mean(d_gen@0.5 - d_F), cell gen/s0.5/contentB/encB. SESOI 0.5 units (about 10% of the
mean B-to-A pole gap, reported beside, never divided by). Decision as in X1: 95% CI excludes 0 and 90% CI inside
+/-SESOI -> trivial; 95% CI excludes 0 -> present (acts differently); 90% CI inside -> absent (acts the same); else
inconclusive. Secondary, descriptive: excess per source (gen, x0, gen_rt, real) x sigma, future hidden, and how the
squared distance splits into the B-to-A axis and the rest, per action group and prefix (steps 0-9).

    python oi1_analysis.py <out json> <n_boot> <unused> <X1 merged dir>
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

SESOI, PRIMARY = 0.5, "gen/s0.5"
GROUPS = {"xyz": slice(0, 3), "rot": slice(3, 6), "grip": slice(6, 7)}


def load(run):
    scenes = {}
    for f in sorted(Path(run, "arrays").glob("*__content.npz")):
        with np.load(f) as z:
            arr = {k.replace("__", "/"): z[k].astype(np.float64) for k in z.files}
        cells = {m.group(1): v for k, v in arr.items() if (m := re.fullmatch(r"p1/(\w+/s[\d.]+)/contentB/encB", k))}
        a = [arr[k] for k in sorted(arr) if re.fullmatch(r"p\d/native_a", k)]
        scenes[f.name.split("__")[0]] = {"b": arr["native_b"], "floor": arr["video_seed_floor"],
                                         "hidden": arr["future_hidden"], "a": a, "cells": cells}
    if len(scenes) != 40:
        raise SystemExit(f"expected 40 scenes, got {len(scenes)}")
    return scenes


def dist(x, b, sl=(slice(None), slice(None))):
    return float(np.sqrt(np.sum((x - b)[sl] ** 2)))


def interval(v, nb, rng):
    reps = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(nb)])
    return np.percentile(reps, [2.5, 97.5]).tolist(), np.percentile(reps, [5, 95]).tolist()


def decide(ci, eq):
    nonzero, inside = ci[0] > 0 or ci[1] < 0, -SESOI < eq[0] and eq[1] < SESOI
    return {(True, True): "trivial", (True, False): "present", (False, True): "absent",
            (False, False): "inconclusive"}[(nonzero, inside)]


def split(sc, name):
    """Share of sum ||X - b||^2 on the B-to-A axis (mean of the two donors' axes), per group and prefix."""
    out = {}
    for label, sl in [("all", (slice(None), slice(None)))] + [(g, (slice(None), s)) for g, s in GROUPS.items()] \
            + [("prefix", (slice(0, 10), slice(None)))]:
        tot = on = 0.0
        for s in sc.values():
            d = (s["cells"][name] - s["b"])[sl]
            tot += np.sum(d ** 2)
            for a in s["a"]:
                g = (a - s["b"])[sl]
                on += np.sum(d * g) ** 2 / np.sum(g ** 2) / len(s["a"])
        out[label] = {"sum_sq": float(tot), "on_axis_share": float(on / tot)}
    return out


def main():
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[4]
    sc = load(run)
    rng = np.random.default_rng(0)
    d_floor = np.array([dist(s["floor"], s["b"]) for s in sc.values()])
    names = sorted(set.intersection(*(set(s["cells"]) for s in sc.values())))
    if PRIMARY not in names:
        raise SystemExit(f"primary cell {PRIMARY} missing")
    rows = {}
    for n in names + ["future_hidden"]:
        d = np.array([dist(s["hidden"] if n == "future_hidden" else s["cells"][n], s["b"]) for s in sc.values()])
        ci, eq = interval(d - d_floor, nb, rng)
        rows[n] = {"mean_d": float(d.mean()), "excess": float((d - d_floor).mean()), "ci95": ci, "ci90": eq,
                   "decision": decide(ci, eq)}
    res = {"n_scenes": len(sc), "n_boot": nb, "sesoi": SESOI, "units": "normalized actions, Frobenius over 32 x 7",
           "floor_mean_d": float(d_floor.mean()),
           "pole_gap_mean_d": float(np.mean([dist(a, s["b"]) for s in sc.values() for a in s["a"]])),
           "primary": {PRIMARY: rows[PRIMARY]}, "cells": rows,
           "split": {n: split(sc, n) for n in ("gen/s0.5", "gen/s0.1", "real/s0.5", "x0/s0.5")}}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("floor_mean_d", "pole_gap_mean_d", "primary")}))
    for n, r in rows.items():
        print(n, round(r["mean_d"], 3), round(r["excess"], 3), [round(x, 3) for x in r["ci95"]], r["decision"])


if __name__ == "__main__":
    main()
