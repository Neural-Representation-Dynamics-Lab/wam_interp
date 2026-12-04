"""JMP2 (pre-registered 2026-11-25 before any data): range and direction of the position read (C24). Imagined arm
already displaced, then still (frame 0 = the real observation): sideways +y / -y and up (+z), pre-moves of 6 / 12 /
18 / 24 / 36 / 48 steps at 0.3 units / step; sigma 1 / 0.5 / 0.3; 40 scenes, SP1 starts and seeds.

    python jump2_analysis.py <out json> <n_boot> <unused> <JMP2 dir>

x = the MEASURED offset along the axis in command units (cm / 1.24, the SP1 render calibration; far pre-moves can
stop short at workspace limits). pol = sum of the policy's 32 xyz commands along the same axis. Slope centred within
scene, 95% CI by bootstrap over scenes, sigma 0.5.
PRIMARY 1 (range, sideways): slope over jump_0 and the far offsets (24 / 36 / 48 steps, both ways). METRIC HOLDS if
CI lower >= 0.7; SATURATES if CI upper < 0.6; else PARTIAL.
PRIMARY 2 (vertical): slope over jump_0 and the up offsets. POSITION READ if CI > 0 and slope >= 0.3; IGNORED if CI
inside +/-0.15; else INCONCLUSIVE.
Descriptive: near sideways slope (6-18 steps; JMP1 found 0.80); mean pol and measured offset per render; sigma 0.3.
Checks: sigma 1 = native; jump_0 offset = 0; measured offsets grow with the pre-move in every direction.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

CM_PER_UNIT = 1.24
AXES = {"py": np.array([0, 1.0, 0]), "ny": np.array([0, 1.0, 0]), "pz": np.array([0, 0, 1.0])}
NEAR, FAR = (6, 12, 18), (24, 36, 48)


def load(run):
    out = {}
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            out[f.name.split("__")[0]] = {k.replace("__", "/"): z[k] for k in z.files}
    return out


def parse(name):
    m = re.fullmatch(r"jump_(py|ny|pz)(\d+)", name)
    return (None, 0) if name == "jump_0" else (m.group(1), int(m.group(2)))


def slope(scenes, names, axis, sigma):
    xs, ys = [], []
    for a in scenes:
        x = np.array([100 * a[f"jump/{n}"] @ axis / CM_PER_UNIT for n in names])
        y = np.array([a[f"scripted/{n}/s{sigma:g}"][:, :3].sum(0) @ axis for n in names])
        xs.append(x - x.mean())
        ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def boot(scenes, names, axis, sigma, nb):
    keys, rng = sorted(scenes), np.random.default_rng(0)
    reps = [slope([scenes[k] for k in rng.choice(keys, len(keys))], names, axis, sigma) for _ in range(nb)]
    return {"est": slope(list(scenes.values()), names, axis, sigma), "ci95": np.quantile(reps, [0.025, 0.975]).tolist()}


def subset(names, dirs, steps):
    return ["jump_0"] + [n for n in names if n != "jump_0" and parse(n)[0] in dirs and parse(n)[1] in steps]


def analyze(scenes, nb, sigma):
    names = sorted({m.group(1) for a in scenes.values() for k in a if (m := re.fullmatch(r"scripted/(jump_\w+)/s[\d.]+", k))})
    far = boot(scenes, subset(names, ("py", "ny"), FAR), AXES["py"], sigma, nb)
    up = boot(scenes, subset(names, ("pz",), NEAR + FAR), AXES["pz"], sigma, nb)
    (flo, fhi), (ulo, uhi) = far["ci95"], up["ci95"]
    R = {"far_sideways": far | {"call": "METRIC HOLDS" if flo >= 0.7 else "SATURATES" if fhi < 0.6 else "PARTIAL"},
         "vertical": up | {"call": "POSITION READ" if ulo > 0 and up["est"] >= 0.3 else "IGNORED"
                           if -0.15 < ulo and uhi < 0.15 else "INCONCLUSIVE"},
         "near_sideways": boot(scenes, subset(names, ("py", "ny"), NEAR), AXES["py"], sigma, nb),
         "dose": {}}
    for n in names:
        d, _ = parse(n)
        axis = AXES[d or "py"]
        R["dose"][n] = {"offset_units": float(np.mean([100 * a[f"jump/{n}"] @ axis / CM_PER_UNIT for a in scenes.values()])),
                        "pol": float(np.mean([a[f"scripted/{n}/s{sigma:g}"][:, :3].sum(0) @ axis for a in scenes.values()]))}
    return R


def selftest():
    rng = np.random.default_rng(0)
    out = {}
    for i in range(40):
        a = {}
        for n in ["jump_0"] + [f"jump_{d}{s}" for d in ("py", "ny", "pz") for s in NEAR + FAR]:
            d, s = parse(n)
            off = np.zeros(3)
            if d:
                off[1 if d != "pz" else 2] = (1 if d != "ny" else -1) * 0.3 * s * CM_PER_UNIT / 100
            a[f"jump/{n}"] = off
            u = 100 * off / CM_PER_UNIT
            c = np.zeros((32, 7))
            c[:8, 1] = np.clip(u[1], -6, 6) / 8 + rng.normal(0, 0.02)      # sideways saturates at 6 units
            c[:8, 2] = 0.0 * u[2] / 8 + rng.normal(0, 0.02)                  # vertical ignored
            a[f"scripted/{n}/s0.5"] = c
        out[f"s{i}"] = a
    r = analyze(out, 200, 0.5)
    assert r["far_sideways"]["call"] == "SATURATES" and r["vertical"]["call"] == "IGNORED", r
    assert r["near_sideways"]["est"] > 0.9
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    scenes = load(run)
    native = all(np.array_equal(a[k], a["base"]) for a in scenes.values() for k in a
                 if k.startswith("scripted/jump_") and k.endswith("/s1"))
    zero = max(float(np.abs(a["jump/jump_0"]).max()) for a in scenes.values())
    mono = {}
    for d in ("py", "ny", "pz"):
        steps = sorted(parse(k[5:])[1] for k in next(iter(scenes.values())) if re.fullmatch(rf"jump/jump_{d}\d+", k))
        mags = [float(np.mean([abs(100 * a[f"jump/jump_{d}{s}"] @ AXES[d]) for a in scenes.values()])) for s in steps]
        mono[d] = {"steps": steps, "offset_cm": mags, "increasing": bool(np.all(np.diff(mags) > 0))}
    R = {"checks": {"sigma1_equals_native": native, "jump_0_max_m": zero, "offsets": mono},
         "sigma0.5": analyze(scenes, nb, 0.5), "sigma0.3": analyze(scenes, nb, 0.3)}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
