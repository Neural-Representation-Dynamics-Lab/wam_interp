"""LOC3 (pre-registered 2026-11-25 before any data): is LOC2's loss of the position read (C28) specific to comparing
with the present, or general disruption? With the video expert's future tokens blind to the current frame, motion
BETWEEN imagined frames is still visible. SP1 speed renders (pz, py x 0.1-0.45) and JMP1 jump renders in the LOC2 2 x 2
(seen / hidden / blind / blind_hidden), sigma 0.5, 40 scenes, SP1 starts and seeds.

    python loc3_analysis.py <out json> <n_boot> <unused> <LOC3 dir>

Speed slope per view as speed_analysis.py (pol along the motion on 32 v, centred within scene x direction); position
slope per view as loc_analysis.py; paired bootstrap over scenes.
PRIMARY (blind speed slope): SPECIFIC if CI lower >= 0.3 (motion inside the future still followed while the position
read is lost); GENERAL if CI upper < 0.15; else PARTIAL. Descriptive: speed slope per view and per window (steps
1-16 vs 17-32: under blind, frame 2 relative to frame 1 is the only motion cue left); position slopes (replicate LOC2).
Checks: seen speed slope = SP1's (0.742323, same calls); seen / hidden / blind position slopes = LOC2's.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sa, la = _mod("speed_analysis"), _mod("loc_analysis")
VIEWS = ("seen", "hidden", "blind", "blind_hidden")
WINDOWS = {"1-16": slice(0, 16), "17-32": slice(16, 32)}


def speed_rows(scenes, view, sl=slice(None)):
    out = []
    for s, a in scenes.items():
        for k in a:
            m = re.fullmatch(rf"(p[yz])_v([\d.]+)/{view}", k)
            if m:
                d, v = m.group(1), float(m.group(2))
                out.append({"scene": s, "d": d, "v": v, "tgt": 32 * v, "pol": float(a[k][sl, :3].sum(0) @ sa.DIRS[d])})
    return out


def analyze(scenes, nb):
    keys, rng = sorted(scenes), np.random.default_rng(0)
    jumps = sorted({k.split("/")[0] for a in scenes.values() for k in a if k.startswith("jump_")})
    rows = {v: speed_rows(scenes, v) for v in VIEWS}
    reps = []
    for _ in range(nb):
        s = rng.choice(keys, len(keys))
        reps.append({v: sa.slope(rows[v], s) for v in VIEWS} |
                    {f"pos/{v}": la.slope([scenes[k] for k in s], jumps, v) for v in VIEWS})
    est = {v: sa.slope(rows[v], keys) for v in VIEWS} | {f"pos/{v}": la.slope(list(scenes.values()), jumps, v)
                                                          for v in VIEWS}
    ci = {k: np.quantile([r[k] for r in reps], [0.025, 0.975]).tolist() for k in est}
    lo, hi = ci["blind"]
    call = "SPECIFIC" if lo >= 0.3 else "GENERAL" if hi < 0.15 else "PARTIAL"
    windows = {v: {w: sa.slope(speed_rows(scenes, v, sl), keys) for w, sl in WINDOWS.items()} for v in VIEWS}
    return {"scenes": len(keys), "call": call, "speed_slope": {v: {"est": est[v], "ci95": ci[v]} for v in VIEWS},
            "position_slope": {v: {"est": est[f"pos/{v}"], "ci95": ci[f"pos/{v}"]} for v in VIEWS},
            "speed_by_window": windows}


def selftest():
    rng = np.random.default_rng(0)
    out = {}
    for i in range(40):
        a = {}
        for v_name, g_speed, g_pos in (("seen", 0.74, 0.8), ("hidden", 0.74, 0.86), ("blind", 0.4, 0.07),
                                       ("blind_hidden", 0.4, 0.08)):
            for d in ("pz", "py"):
                for v in (0.1, 0.2, 0.3, 0.45):
                    c = np.zeros((32, 7))
                    c[:, :3] = sa.DIRS[d] * g_speed * v + rng.normal(0, 0.01, 3)
                    a[f"{d}_v{v:g}/{v_name}"] = c
            for n in ["jump_0"] + [f"jump_{d}{s}" for d in ("py", "ny") for s in (6, 12, 18)]:
                c = np.zeros((32, 7))
                c[:8, 1] = g_pos * la.ja.x_of(n) / 8 + rng.normal(0, 0.02)
                a[f"{n}/{v_name}"] = c
        out[f"s{i}"] = a
    r = analyze(out, 200)
    assert r["call"] == "SPECIFIC" and abs(r["speed_slope"]["seen"]["est"] - 0.74) < 0.02, r["speed_slope"]
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(la.load(run), nb)
    R["checks"] = {"seen_speed_equals_sp1": abs(R["speed_slope"]["seen"]["est"] - 0.7423229674583262) < 1e-6}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
