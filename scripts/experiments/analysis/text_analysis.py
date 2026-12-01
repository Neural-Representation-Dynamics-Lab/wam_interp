"""L1 (pre-stated 2026-11-25 before data): can language alone make Faster-WAM imagine and command an untrained motion?

    python text_analysis.py <out json> <n_boot> <unused> <sweep out dir>

Per scene: the chunk for the native task prompt and for six untrained directional instructions (both experts get the
text). Displacement = sum of the 32 xyz commands (controller units; robosuite base frame: x forward, y left, z up).
PRIMARY ("up"): commanded displacement along +z, instruction minus native, 95% CI over scenes > 0 -> language alone
produces the untrained motion. Descriptive: the same for every direction, and the 6 x 6 matrix of displacement along
each direction per instruction (diagonal dominance = directionally selective).
"""
import json
import sys
from pathlib import Path

import numpy as np

DIRS = {"up": (0, 0, 1), "down": (0, 0, -1), "left": (0, 1, 0), "right": (0, -1, 0), "forward": (1, 0, 0),
        "back": (-1, 0, 0)}


def analyze(units, nb):
    rng = np.random.default_rng(0)
    R = {"scenes": len(units), "by_direction": {}, "matrix": {}}
    for name, d in DIRS.items():
        d = np.asarray(d, float)
        diff = np.array([(u[name][:, :3].sum(0) - u["native"][:, :3].sum(0)) @ d for u in units])
        reps = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(nb)]
        lo, hi = np.quantile(reps, [0.025, 0.975])
        R["by_direction"][name] = {"est": float(diff.mean()), "ci95": [float(lo), float(hi)],
                                   "call": "moves as instructed" if lo > 0 else "against" if hi < 0 else "no evidence"}
        R["matrix"][name] = {m: float(np.mean([(u[name][:, :3].sum(0) - u["native"][:, :3].sum(0)) @ np.asarray(e, float)
                                               for u in units])) for m, e in DIRS.items()}
    R["primary_up"] = R["by_direction"]["up"]
    return R


def selftest():
    rng = np.random.default_rng(0)
    units = []
    for _ in range(40):
        native = rng.normal(0, 0.1, (32, 7))
        u = {"native": native}
        for name, d in DIRS.items():
            u[name] = native + np.r_[0.2 * np.asarray(d, float), 0, 0, 0, 0] + rng.normal(0, 0.05, (32, 7))
        units.append(u)
    R = analyze(units, 200)
    assert all(v["call"] == "moves as instructed" for v in R["by_direction"].values()), R["by_direction"]
    units = [{"native": u["native"], **{n: u["native"] + rng.normal(0, 0.05, (32, 7)) for n in DIRS}} for u in units]
    assert analyze(units, 200)["primary_up"]["call"] == "no evidence"
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    units = []
    for f in sorted(Path(run, "arrays").glob("*__text.npz")):
        with np.load(f) as z:
            units.append({"native": z["native"].astype(float), **{n: z[f"text__{n}"].astype(float) for n in DIRS}})
    R = analyze(units, nb)
    out.write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
