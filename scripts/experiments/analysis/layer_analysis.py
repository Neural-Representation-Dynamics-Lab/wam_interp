"""LAYER1 (pre-registered 2026-11-25 before any data): which of the action expert's read layers carry the imagined
position (C24)? Displaced-arm renders (jump_py12 / ny12 / py18 / ny18, sigma 0.5) have their future K/V patched into
the still render's (jump_0) at one read layer (only), at all but one (drop), or at all (all). 40 scenes, SP1 starts and
seeds.

    python layer_analysis.py <out json> <n_boot> <unused> <LAYER1 dir>

Offset slope per patch (pol along +y on the commanded offset, centred within scene over jump_0 and the 4 renders),
95% CI by bootstrap over scenes. S = slope with all read layers patched.
PROFILE: CONCENTRATED if the best single layer reaches >= 0.7 S; DISTRIBUTED if no single layer reaches 0.3 S; else
MIXED. NECESSARY: a layer whose drop leaves <= 0.7 S. Prior (Oct, task redirect): the last read layer alone carried
~70% of the all-layer effect, which predicts CONCENTRATED at the last layer.
Check: the direct injection slope (current-frame tokens from the render too) close to S.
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
    for f in sorted(Path(run, "arrays").glob("*__layer.npz")):
        with np.load(f) as z:
            out[f.name.split("__")[0]] = {k.replace("__", "/"): z[k] for k in z.files}
    if not out:
        raise SystemExit(f"no layer arrays under {run}")
    return out


def slope(scenes, names, tag):
    xs, ys = [], []
    for a in scenes:
        x = np.array([0.0] + [ja.x_of(n) for n in names])
        y = np.array([a["jump_0/all"][:, :3].sum(0) @ ja.Y] + [a[f"{n}/{tag}"][:, :3].sum(0) @ ja.Y for n in names])
        xs.append(x - x.mean())
        ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def analyze(scenes, nb):
    first = next(iter(scenes.values()))
    names = sorted({k.split("/")[0] for k in first if k.endswith("/all") and k != "jump_0/all"})
    layers = sorted({int(m.group(1)) for k in first if (m := re.fullmatch(r"jump_\w+/only/L(\d+)", k))})
    tags = ["all", "direct"] + [f"only/L{l}" for l in layers] + [f"drop/L{l}" for l in layers]
    keys, rng = sorted(scenes), np.random.default_rng(0)
    reps = []
    for _ in range(nb):
        s = [scenes[k] for k in rng.choice(keys, len(keys))]
        reps.append({t: slope(s, names, t) for t in tags})
    est = {t: slope(list(scenes.values()), names, t) for t in tags}
    ci = {t: np.quantile([r[t] for r in reps], [0.025, 0.975]).tolist() for t in tags}
    s_all = est["all"]
    best = max(layers, key=lambda l: est[f"only/L{l}"])
    profile = ("CONCENTRATED" if est[f"only/L{best}"] >= 0.7 * s_all else "DISTRIBUTED"
               if max(est[f"only/L{l}"] for l in layers) < 0.3 * s_all else "MIXED")
    return {"scenes": len(keys), "layers": layers, "renders": names, "profile": profile, "best_layer": best,
            "necessary": [l for l in layers if est[f"drop/L{l}"] <= 0.7 * s_all],
            "slope": {t: {"est": est[t], "ci95": ci[t]} for t in tags}}


def selftest():
    rng = np.random.default_rng(0)
    layers = (0, 4, 8, 12, 16, 20, 24, 28)
    share = {l: (0.8 if l == 28 else 0.03) for l in layers}
    out = {}
    for i in range(40):
        a = {}
        c = np.zeros((32, 7))
        c[:8, 1] = rng.normal(0, 0.02)
        a["jump_0/all"] = c
        for n in ("jump_py12", "jump_ny12", "jump_py18", "jump_ny18"):
            def chunk(g):
                c = np.zeros((32, 7))
                c[:8, 1] = g * ja.x_of(n) / 8 + rng.normal(0, 0.02)
                return c
            a[f"{n}/all"], a[f"{n}/direct"] = chunk(0.8), chunk(0.8)
            for l in layers:
                a[f"{n}/only/L{l}"] = chunk(0.8 * share[l])
                a[f"{n}/drop/L{l}"] = chunk(0.8 * (1 - share[l]))
        out[f"s{i}"] = a
    r = analyze(out, 200)
    assert r["profile"] == "CONCENTRATED" and r["best_layer"] == 28 and r["necessary"] == [28], r
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(load(run), nb)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
