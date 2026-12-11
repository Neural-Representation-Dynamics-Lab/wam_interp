"""LATE1 (pre-registered 2026-11-25 before any data): C31 suggests imagined frame 1 is read against the present image
and frame 2 against frame 1. Renders still for 16 steps, then a sideways move of 6 / 12 steps (+y, -y; late_0 =
still), so only the second imagined latent frame shows motion; in LOC2's 2 x 2 (seen / hidden / blind /
blind_hidden), sigma 0.5, 40 scenes, SP1 starts and seeds. The same run's jump renders (moves before frame 1) are
the contrast.

    python late_analysis.py <out json> <n_boot> <unused> <LATE1 dir>

x = the move's commanded displacement along +y (+-0.3 n units); pol = the policy's xyz commands along +y summed over
the chunk (and over steps 17-32). Slope centred within scene, paired bootstrap over scenes.
PRIMARY (blind, whole chunk): CHAINED (frame 2 read against frame 1, so it survives without the present) if CI lower
> 0.2 and slope >= half the seen slope; ANCHORED (every frame read against the present) if CI upper < 0.15; else
PARTIAL. Descriptive: steps 1-16 (a response there would anticipate the move), steps 17-32, all views; jump renders
per view (replicate C28: lost under blind).
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("loc_analysis", Path(__file__).with_name("loc_analysis.py"))
la = importlib.util.module_from_spec(spec)
spec.loader.exec_module(la)
VIEWS = ("seen", "hidden", "blind", "blind_hidden")
WINDOWS = {"all": slice(None), "1-16": slice(0, 16), "17-32": slice(16, 32)}


def x_late(name):
    m = re.fullmatch(r"late_(py|ny)(\d+)", name)
    return 0.0 if name == "late_0" else (1 if m.group(1) == "py" else -1) * 0.3 * int(m.group(2))


def slope(scenes, names, view, sl):
    xs, ys = [], []
    for a in scenes:
        x = np.array([x_late(n) for n in names])
        y = np.array([a[f"{n}/{view}"][sl, :3].sum(0) @ la.ja.Y for n in names])
        xs.append(x - x.mean())
        ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def analyze(scenes, nb):
    late = sorted({k.split("/")[0] for a in scenes.values() for k in a if k.startswith("late_")})
    jumps = sorted({k.split("/")[0] for a in scenes.values() for k in a if k.startswith("jump_")})
    keys, rng = sorted(scenes), np.random.default_rng(0)
    reps = []
    for _ in range(nb):
        s = [scenes[k] for k in rng.choice(keys, len(keys))]
        reps.append({(v, w): slope(s, late, v, sl) for v in VIEWS for w, sl in WINDOWS.items()}
                    | {("jump", v): la.slope(s, jumps, v) for v in VIEWS})
    allv = list(scenes.values())
    est = {(v, w): slope(allv, late, v, sl) for v in VIEWS for w, sl in WINDOWS.items()} \
        | {("jump", v): la.slope(allv, jumps, v) for v in VIEWS}
    ci = {k: np.quantile([r[k] for r in reps], [0.025, 0.975]).tolist() for k in est}
    b, (lo, hi), seen = est[("blind", "all")], ci[("blind", "all")], est[("seen", "all")]
    call = "CHAINED" if lo > 0.2 and b >= 0.5 * seen else "ANCHORED" if hi < 0.15 else "PARTIAL"
    return {"scenes": len(keys), "renders": late, "call": call,
            "late": {f"{v}/{w}": {"est": est[(v, w)], "ci95": ci[(v, w)]} for v in VIEWS for w in WINDOWS},
            "jump": {v: {"est": est[("jump", v)], "ci95": ci[("jump", v)]} for v in VIEWS}}


def selftest():
    rng = np.random.default_rng(0)
    out = {}
    for i in range(40):
        a = {}
        for v, g_late, g_jump in (("seen", 0.8, 0.8), ("hidden", 0.8, 0.86), ("blind", 0.6, 0.07),
                                  ("blind_hidden", 0.6, 0.08)):
            for n in ["late_0"] + [f"late_{d}{s}" for d in ("py", "ny") for s in (6, 12)]:
                c = np.zeros((32, 7))
                c[16:24, 1] = g_late * x_late(n) / 8 + rng.normal(0, 0.02)
                a[f"{n}/{v}"] = c
            for n in ["jump_0"] + [f"jump_{d}{s}" for d in ("py", "ny") for s in (6, 12, 18)]:
                c = np.zeros((32, 7))
                c[:8, 1] = g_jump * la.ja.x_of(n) / 8 + rng.normal(0, 0.02)
                a[f"{n}/{v}"] = c
        out[f"s{i}"] = a
    r = analyze(out, 200)
    assert r["call"] == "CHAINED" and abs(r["late"]["seen/1-16"]["est"]) < 0.05, r["late"]
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(la.load(run), nb)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
