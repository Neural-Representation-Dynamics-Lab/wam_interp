"""PR1 (pre-registered 2026-11-25 before any data): when the action expert moves to where the imagined arm is (C24),
which state does it read that position against? The proprio input's end-effector position is shifted sideways by
d in {-3, -1.5, 0, 1.5, 3} cm, for the action expert only (variant "action") or the video expert only ("video");
futures: jump_0 (arm still where it is), jump_py12 / jump_ny12 (arm displaced 4.4 cm, then still), injected at
sigma 0.5; plus the native one-pass future. 40 scenes, SP1 starts and seeds.

    python pshift_analysis.py <out json> <n_boot> <unused> <PR1 dir>

pol = sum of the policy's 32 xyz commands along +y (command units). x = -d / 1.24 (the shift in command units; SP1
sideways renders: 1.24 cm per unit), so a controller acting on "imagined position minus proprio position" has slope 1.
Slope centred within scene x future, pooled over the three rendered futures, 95% CI by bootstrap over scenes.
PRIMARY (variant action): PROPRIO REFERENCE if CI > 0 and slope >= 0.3; PROPRIO IGNORED if CI inside +/-0.15;
REVERSED if CI < 0 and slope <= -0.3; else INCONCLUSIVE. Secondary: variant video; native future (no picture) for
both variants; per future. Descriptive: the imagined offset's slope at d = 0 (replicates C24 with 3 renders).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

Y, CM_PER_UNIT = np.array([0, 1.0, 0]), 1.24
RENDERS = ("jump_0", "jump_py12", "jump_ny12")
OFFSET = {"jump_0": 0.0, "jump_py12": 3.6, "jump_ny12": -3.6}       # pre-move in command units (12 steps x 0.3)


def load(run):
    out = {}
    for f in sorted(Path(run, "arrays").glob("*__pshift.npz")):
        with np.load(f) as z:
            out[f.name.split("__")[0]] = {k.replace("__", "/"): z[k] for k in z.files}
    if not out:
        raise SystemExit(f"no pshift arrays under {run}")
    return out


def shifts(scenes):
    return sorted({float(m.group(1)) for a in scenes.values() for k in a if (m := re.fullmatch(r".+/d(-?[\d.]+)", k))})


def slope(scenes, futures, variant, ds):
    xs, ys = [], []
    for a in scenes:
        for n in futures:
            x = np.array([-d / CM_PER_UNIT for d in ds])
            y = np.array([a[f"{n}/{variant}/d{d:g}"][:, :3].sum(0) @ Y for d in ds])
            xs.append(x - x.mean())
            ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def boot(fn, scenes, nb):
    keys, rng = sorted(scenes), np.random.default_rng(0)
    reps = [fn([scenes[k] for k in rng.choice(keys, len(keys))]) for _ in range(nb)]
    return {"est": fn(list(scenes.values())), "ci95": np.quantile(reps, [0.025, 0.975]).tolist()}


def call(r):
    (lo, hi), b = r["ci95"], r["est"]
    return ("PROPRIO REFERENCE" if lo > 0 and b >= 0.3 else "PROPRIO IGNORED" if -0.15 < lo and hi < 0.15
            else "REVERSED" if hi < 0 and b <= -0.3 else "INCONCLUSIVE")


def analyze(scenes, nb):
    ds = shifts(scenes)
    R = {"shifts_cm": ds, "scenes": len(scenes)}
    for variant in ("action", "video"):
        r = boot(lambda s, v=variant: slope(s, RENDERS, v, ds), scenes, nb)
        R[f"{variant}/rendered"] = r | {"call": call(r)}
        R[f"{variant}/native"] = boot(lambda s, v=variant: slope(s, ["native"], v, ds), scenes, nb)
        R[f"{variant}/per_future"] = {n: slope(list(scenes.values()), [n], variant, ds) for n in RENDERS}

    def offset_slope(s):
        xs, ys = [], []
        for a in s:
            x = np.array([OFFSET[n] for n in RENDERS])
            y = np.array([a[f"{n}/action/d0"][:, :3].sum(0) @ Y for n in RENDERS])
            xs.append(x - x.mean())
            ys.append(y - y.mean())
        x, y = np.concatenate(xs), np.concatenate(ys)
        return float((x * y).sum() / (x * x).sum())
    R["imagined_offset_slope_d0"] = boot(offset_slope, scenes, nb)
    return R


def selftest():
    rng = np.random.default_rng(0)

    def fake(gain):
        out = {}
        for i in range(40):
            a = {}
            for n in ("native",) + RENDERS:
                for v in ("action", "video"):
                    for d in (-3.0, -1.5, 0.0, 1.5, 3.0):
                        c = np.zeros((32, 7))
                        c[:8, 1] = (gain * -d / CM_PER_UNIT + 0.8 * OFFSET.get(n, 0.0)) / 8 + rng.normal(0, 0.02)
                        a[f"{n}/{v}/d{d:g}"] = c
            out[f"s{i}"] = a
        return out
    assert analyze(fake(0.7), 200)["action/rendered"]["call"] == "PROPRIO REFERENCE"
    r = analyze(fake(0.0), 200)
    assert r["action/rendered"]["call"] == "PROPRIO IGNORED" and abs(r["imagined_offset_slope_d0"]["est"] - 0.8) < 0.05
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(load(run), nb)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
