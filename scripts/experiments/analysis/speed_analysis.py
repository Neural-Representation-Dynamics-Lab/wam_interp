"""SP1 (pre-registered 2026-11-25 before any data): does the action expert execute the imagined SPEED (metric reading),
or pull it toward training-typical speeds (compression)? Rendered futures of straight motions (pz, py) at command
speeds v in {0.1, 0.2, 0.3, 0.45}, injected at sigma 0.5 / 0.3 (O1 found 0.94 of the way at v = 0.3 only).

    python speed_analysis.py <out json> <n_boot> <unused> <sweep out dir>

Per scene, direction d, speed v: pol = sum of the policy's 32 decoded xyz commands along d (command units);
tgt = sum of the scripted commands along d (= 32 v); vid = render end-effector displacement along d (cm).
TRACKABILITY GATE (per direction, mean over scenes): vid(v) / (v / 0.1 * vid(0.1)) must lie in [0.8, 1.2]; speeds
that fail are dropped from the primary (the video would not show the commanded speed).
PRIMARY (sigma 0.5): slope of pol on tgt after centring both within (scene, direction), pooled; 95% CI by bootstrap
over scenes. METRIC: CI inside [0.8, 1.2]. COMPRESSED: CI upper < 0.8. EXPANDED: CI lower > 1.2. Else INCONCLUSIVE.
Descriptive: mean pol by (d, v); vid by (d, v); sigma 0.3; sigma 1 must equal native (checked).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

DIRS = {"pz": np.array([0, 0, 1.0]), "py": np.array([0, 1.0, 0])}


def load(run, sigma):
    rows = []
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            a = {k.replace("__", "/"): z[k] for k in z.files}
        names = sorted({m.group(1) for k in a if (m := re.fullmatch(r"scripted/(p[yz]_v[\d.]+)/s[\d.]+", k))})
        for n in names:
            d, v = n.split("_v")
            u = DIRS[d]
            e = a[f"eef/{n}"]
            rows.append({"scene": f.name.split("__")[0], "d": d, "v": float(v),
                         "pol": float(a[f"scripted/{n}/s{sigma:g}"][:, :3].sum(0) @ u),
                         "tgt": float(a[f"target/scripted/{n}"][:, :3].sum(0) @ u),
                         "vid": float(100 * (e[-1] - e[0]) @ u),
                         "native": bool(np.array_equal(a[f"scripted/{n}/s{sigma:g}"], a["base"]))})
    if not rows:
        raise SystemExit(f"no speed arrays at sigma {sigma} under {run}")
    return rows


def gate(rows):
    keep = {}
    for d in DIRS:
        vs = sorted({r["v"] for r in rows if r["d"] == d})
        vid = {v: np.mean([r["vid"] for r in rows if r["d"] == d and r["v"] == v]) for v in vs}
        lin = {v: vid[v] / (v / vs[0] * vid[vs[0]]) for v in vs}
        keep[d] = {"vid_cm": vid, "linearity": lin, "kept": [v for v in vs if 0.8 <= lin[v] <= 1.2]}
    return keep


def slope(rows, scenes):
    xs, ys = [], []
    for s in scenes:
        for d in DIRS:
            g = [r for r in rows if r["scene"] == s and r["d"] == d]
            if len(g) > 1:
                x, y = np.array([r["tgt"] for r in g]), np.array([r["pol"] for r in g])
                xs.append(x - x.mean())
                ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def analyze(rows, keep, nb):
    rows = [r for r in rows if r["v"] in keep[r["d"]]["kept"]]
    scenes = sorted({r["scene"] for r in rows})
    rng = np.random.default_rng(0)
    reps = [slope(rows, rng.choice(scenes, len(scenes))) for _ in range(nb)]
    lo, hi = np.quantile(reps, [0.025, 0.975]).tolist()
    call = ("METRIC" if 0.8 <= lo and hi <= 1.2 else "COMPRESSED" if hi < 0.8 else "EXPANDED" if lo > 1.2
            else "INCONCLUSIVE")
    means = {f"{d}_v{v:g}": {"pol": float(np.mean([r["pol"] for r in rows if r["d"] == d and r["v"] == v])),
                             "tgt": float(np.mean([r["tgt"] for r in rows if r["d"] == d and r["v"] == v]))}
             for d in DIRS for v in keep[d]["kept"]}
    return {"slope": {"est": slope(rows, scenes), "ci95": [lo, hi], "call": call, "scenes": len(scenes)},
            "means": means}


def selftest():
    rng = np.random.default_rng(0)

    def rows(gain, sat):
        out = []
        for i in range(40):
            for d in DIRS:
                for v in (0.1, 0.2, 0.3, 0.45):
                    tgt = 32 * v
                    out.append({"scene": f"s{i}", "d": d, "v": v, "tgt": tgt, "vid": 23 * v * (1 - sat * v),
                                "pol": gain * tgt + 1.0 + rng.normal(0, 0.3), "native": False})
        return out
    r = rows(1.0, 0.0)
    assert analyze(r, gate(r), 300)["slope"]["call"] == "METRIC"
    r = rows(0.4, 0.0)
    assert analyze(r, gate(r), 300)["slope"]["call"] == "COMPRESSED"
    assert gate(rows(1.0, 1.0))["pz"]["kept"] == [0.1, 0.2]          # saturating renders drop the top speeds
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    r5 = load(run, 0.5)
    keep = gate(r5)
    R = {"gate": keep, "sigma0.5": analyze(r5, keep, nb), "sigma0.3": analyze(load(run, 0.3), keep, nb),
         "sigma1_equals_native": all(r["native"] for r in load(run, 1.0))}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
