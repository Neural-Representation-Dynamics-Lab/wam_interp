"""LOC1 (pre-registered 2026-11-25 before any data): the robot goes to where the imagined arm is (C24) and does not read
the present position from proprio (C26). Who compares the imagined arm with the present image: the action expert,
by attending to the current-frame tokens, or the video expert, whose future tokens attend to the current frame?
JMP1 renders (sigma 0.5) with the action expert's attention to the current-frame tokens open (seen) or knocked out at
every read layer (hidden). 40 scenes, SP1 starts and seeds.

    python loc_analysis.py <out json> <n_boot> <unused> <LOC1 dir>

Offset slope as jump_analysis.py (pol along +y on the pre-move's commanded displacement, centred within scene), per
view; paired bootstrap over scenes. VIDEO EXPERT: hidden slope >= 0.6 and the 95% CI of hidden - seen inside +/-0.1.
ACTION EXPERT: hidden slope CI upper < 0.3. MIXED: hidden CI lower >= 0.3 and the difference CI excludes 0 with
|difference| >= 0.1. Else INCONCLUSIVE. Descriptive: native hidden vs native seen (size of the knockout without a
rendered future); per-window response. Checks (from the run): native seen = base; hiding changes native.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("jump_analysis", Path(__file__).with_name("jump_analysis.py"))
ja = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ja)


def load(run):
    out = {}
    for f in sorted(Path(run, "arrays").glob("*__present.npz")):
        with np.load(f) as z:
            out[f.name.split("__")[0]] = {k.replace("__", "/"): z[k] for k in z.files}
    if not out:
        raise SystemExit(f"no present arrays under {run}")
    return out


def slope(scenes, names, view, sl=slice(None)):
    xs, ys = [], []
    for a in scenes:
        x = np.array([ja.x_of(n) for n in names])
        y = np.array([a[f"{n}/{view}"][sl, :3].sum(0) @ ja.Y for n in names])
        xs.append(x - x.mean())
        ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def analyze(scenes, nb):
    names = sorted({m.group(1) for a in scenes.values() for k in a if (m := re.fullmatch(r"(jump_\w+)/seen", k))})
    keys, rng = sorted(scenes), np.random.default_rng(0)
    reps = []
    for _ in range(nb):
        s = [scenes[k] for k in rng.choice(keys, len(keys))]
        reps.append({v: slope(s, names, v) for v in ("seen", "hidden")})
    est = {v: slope(list(scenes.values()), names, v) for v in ("seen", "hidden")}
    ci = lambda f: np.quantile([f(r) for r in reps], [0.025, 0.975]).tolist()  # noqa: E731
    h_lo, h_hi = ci(lambda r: r["hidden"])
    d_lo, d_hi = ci(lambda r: r["hidden"] - r["seen"])
    d = est["hidden"] - est["seen"]
    call = ("VIDEO EXPERT" if est["hidden"] >= 0.6 and -0.1 < d_lo and d_hi < 0.1 else "ACTION EXPERT" if h_hi < 0.3
            else "MIXED" if h_lo >= 0.3 and (d_lo > 0 or d_hi < 0) and abs(d) >= 0.1 else "INCONCLUSIVE")
    native = [float(np.linalg.norm(a["native/hidden"] - a["native/seen"])) for a in scenes.values()]
    return {"scenes": len(keys), "renders": names, "call": call,
            "slope": {"seen": {"est": est["seen"], "ci95": ci(lambda r: r["seen"])},
                      "hidden": {"est": est["hidden"], "ci95": [h_lo, h_hi]}},
            "hidden_minus_seen": {"est": d, "ci95": [d_lo, d_hi]},
            "by_window": {v: {w: slope(list(scenes.values()), names, v, sl) for w, sl in ja.WINDOWS.items()}
                          for v in ("seen", "hidden")},
            "native_knockout_change_mean_norm": float(np.mean(native))}


def selftest():
    rng = np.random.default_rng(0)

    def fake(g_seen, g_hidden):
        out = {}
        for i in range(40):
            a = {}
            for n in ["jump_0"] + [f"jump_{d}{s}" for d in ("py", "ny") for s in (6, 12, 18)] + ["native"]:
                for v, g in (("seen", g_seen), ("hidden", g_hidden)):
                    c = np.zeros((32, 7))
                    c[:8, 1] = g * (ja.x_of(n) if n != "native" else 0.0) / 8 + rng.normal(0, 0.02)
                    a[f"{n}/{v}"] = c
            out[f"s{i}"] = a
        return out
    assert analyze(fake(0.8, 0.8), 200)["call"] == "VIDEO EXPERT"
    assert analyze(fake(0.8, 0.05), 200)["call"] == "ACTION EXPERT"
    assert analyze(fake(0.8, 0.45), 200)["call"] == "MIXED"
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(load(run), nb)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
