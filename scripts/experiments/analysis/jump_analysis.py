"""JMP1 (pre-registered 2026-11-25 before any data): does the action expert read WHERE the imagined arm is, or only
how it moves within the imagined future? Renders in which the arm is already displaced sideways (an unrecorded
pre-move of 6 / 12 / 18 steps at 0.3 units / step, +y and -y; jump_0 = none) and then stays still, while frame 0 is
the unit's own observation. Sigma 1 / 0.5 / 0.3, 40 scenes (SP1 starts and seeds).

    python jump_analysis.py <out json> <n_boot> <unused> <JMP1 dir>

x = the pre-move's commanded displacement along +y (+-0.3 n command units); pol = sum of the policy's 32 xyz
commands along +y. Slope of pol on x, centred within scene over all 7 renders, 95% CI by bootstrap over scenes.
PRIMARY (sigma 0.5): POSITION READ if CI > 0 and slope >= 0.3; POSITION IGNORED if CI inside +/-0.15; else
INCONCLUSIVE. 1 = the robot moves to the imagined position; 0 = it reads only motion inside the future.
Descriptive: sigma 0.3; measured offsets (cm) per size; where in the chunk the response lands (steps 1-8, 9-16,
17-32 share of the slope). Checks: sigma 1 = native; jump_0 offset = 0; the measured offset grows with the pre-move
(18-step / 6-step offset ratio in [2.4, 3.6]).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

Y = np.array([0, 1.0, 0])
SPEED = 0.3
WINDOWS = {"1-8": slice(0, 8), "9-16": slice(8, 16), "17-32": slice(16, 32)}


def load(run):
    scenes = {}
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            scenes[f.name.split("__")[0]] = {k.replace("__", "/"): z[k] for k in z.files}
    return scenes


def x_of(name):
    m = re.fullmatch(r"jump_(py|ny)(\d+)", name)
    return 0.0 if name == "jump_0" else (1 if m.group(1) == "py" else -1) * SPEED * int(m.group(2))


def slope(scenes, names, sigma, sl=slice(None)):
    xs, ys = [], []
    for a in scenes:
        x = np.array([x_of(n) for n in names])
        y = np.array([a[f"scripted/{n}/s{sigma:g}"][sl, :3].sum(0) @ Y for n in names])
        xs.append(x - x.mean())
        ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def analyze(scenes, nb, sigma):
    names = sorted({m.group(1) for a in scenes.values() for k in a if (m := re.fullmatch(r"scripted/(jump_\w+)/s[\d.]+", k))})
    keys = sorted(scenes)
    rng = np.random.default_rng(0)
    reps = [slope([scenes[k] for k in rng.choice(keys, len(keys))], names, sigma) for _ in range(nb)]
    est, (lo, hi) = slope(list(scenes.values()), names, sigma), np.quantile(reps, [0.025, 0.975]).tolist()
    call = "POSITION READ" if lo > 0 and est >= 0.3 else "POSITION IGNORED" if -0.15 < lo and hi < 0.15 \
        else "INCONCLUSIVE"
    return {"slope": est, "ci95": [lo, hi], "call": call, "scenes": len(keys), "renders": names,
            "by_window": {w: slope(list(scenes.values()), names, sigma, sl) for w, sl in WINDOWS.items()}}


def selftest():
    rng = np.random.default_rng(0)

    def fake(gain):
        out = {}
        for i in range(40):
            a = {}
            for n in ["jump_0"] + [f"jump_{d}{s}" for d in ("py", "ny") for s in (6, 12, 18)]:
                c = np.zeros((32, 7))
                c[:8, 1] = gain * x_of(n) / 8 + rng.normal(0, 0.02)
                a[f"scripted/{n}/s0.5"] = c
            out[f"s{i}"] = a
        return out
    assert analyze(fake(0.6), 200, 0.5)["call"] == "POSITION READ"
    assert analyze(fake(0.0), 200, 0.5)["call"] == "POSITION IGNORED"
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    scenes = load(run)
    cm = {n: float(np.mean([100 * a[f"jump/{n}"] @ Y for a in scenes.values()]))
          for n in sorted({k[5:] for a in scenes.values() for k in a if k.startswith("jump/")})}
    native = all(np.array_equal(a[k], a["base"]) for a in scenes.values() for k in a
                 if k.startswith("scripted/jump_") and k.endswith("/s1"))
    ratio = {d: cm[f"jump_{d}18"] / cm[f"jump_{d}6"] for d in ("py", "ny")}
    R = {"checks": {"sigma1_equals_native": native, "jump_0_cm": cm["jump_0"], "offset_cm": cm,
                    "ratio_18_over_6": ratio, "ratio_ok": all(2.4 <= r <= 3.6 for r in ratio.values())},
         "sigma0.5": analyze(scenes, nb, 0.5), "sigma0.3": analyze(scenes, nb, 0.3)}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
