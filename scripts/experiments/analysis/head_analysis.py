"""HEAD1 (pre-registered 2026-11-25 before any data): which heads of the last read layer (28; C34) carry the imagined
position? Displaced-arm renders' future K/V patched into the still render's at layer 28 in all heads, one head, or all
heads but one; sigma 0.5, 40 scenes, SP1 starts and seeds.

    python head_analysis.py <out json> <n_boot> <unused> <HEAD1 dir>

Offset slope per patch (as layer_analysis.py, base = the still render at x = 0), 95% CI by bootstrap over scenes.
S = all heads of the layer. PROFILE: FEW HEADS if the best single head reaches >= 0.5 S; DISTRIBUTED if no single head
reaches 0.15 S; else MIXED. NECESSARY heads: drop leaves <= 0.8 S. Descriptive: the 5 largest single heads, the sum
of single-head slopes over S (additivity). Check: S reproduces LAYER1's only/L28 slope (0.601).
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
    for f in sorted(Path(run, "arrays").glob("*__head.npz")):
        with np.load(f) as z:
            out[f.name.split("__")[0]] = {k.replace("__", "/"): z[k] for k in z.files}
    if not out:
        raise SystemExit(f"no head arrays under {run}")
    return out


def slope(scenes, names, base, tag):
    xs, ys = [], []
    for a in scenes:
        x = np.array([0.0] + [ja.x_of(n) for n in names])
        y = np.array([a[base][:, :3].sum(0) @ ja.Y] + [a[f"{n}/{tag}"][:, :3].sum(0) @ ja.Y for n in names])
        xs.append(x - x.mean())
        ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def analyze(scenes, nb):
    first = next(iter(scenes.values()))
    base = next(k for k in first if re.fullmatch(r"jump_0/L\d+", k))
    layer_tag = base.split("/")[1]
    names = sorted({k.split("/")[0] for k in first if k.endswith(f"/{layer_tag}") and k != base})
    heads = sorted({int(m.group(1)) for k in first if (m := re.fullmatch(r"jump_\w+/h(\d+)", k))})
    tags = [layer_tag] + [f"h{h}" for h in heads] + [f"drop_h{h}" for h in heads]
    keys, rng = sorted(scenes), np.random.default_rng(0)
    reps = []
    for _ in range(nb):
        s = [scenes[k] for k in rng.choice(keys, len(keys))]
        reps.append({t: slope(s, names, base, t) for t in tags})
    est = {t: slope(list(scenes.values()), names, base, t) for t in tags}
    ci = {t: np.quantile([r[t] for r in reps], [0.025, 0.975]).tolist() for t in tags}
    s_l = est[layer_tag]
    single = {h: est[f"h{h}"] for h in heads}
    best = max(single, key=single.get)
    profile = ("FEW HEADS" if single[best] >= 0.5 * s_l else "DISTRIBUTED" if single[best] < 0.15 * s_l else "MIXED")
    top = sorted(single, key=single.get, reverse=True)[:5]
    return {"scenes": len(keys), "layer": layer_tag, "heads": len(heads), "profile": profile, "S": s_l,
            "S_ci95": ci[layer_tag], "top5": [{"head": h, "est": single[h], "ci95": ci[f"h{h}"]} for h in top],
            "necessary": [h for h in heads if est[f"drop_h{h}"] <= 0.8 * s_l],
            "sum_single_over_S": float(sum(single.values()) / s_l),
            "slope": {t: {"est": est[t], "ci95": ci[t]} for t in tags}}


def selftest():
    rng = np.random.default_rng(0)
    share = {h: (0.6 if h == 3 else 0.02) for h in range(24)}
    out = {}
    for i in range(40):
        a = {}
        c = np.zeros((32, 7))
        c[:8, 1] = rng.normal(0, 0.02)
        a["jump_0/L28"] = c
        for n in ("jump_py12", "jump_ny12", "jump_py18", "jump_ny18"):
            def chunk(g):
                c = np.zeros((32, 7))
                c[:8, 1] = g * ja.x_of(n) / 8 + rng.normal(0, 0.02)
                return c
            a[f"{n}/L28"] = chunk(0.6)
            for h in range(24):
                a[f"{n}/h{h}"] = chunk(0.6 * share[h])
                a[f"{n}/drop_h{h}"] = chunk(0.6 * (1 - share[h]))
        out[f"s{i}"] = a
    r = analyze(out, 200)
    assert r["profile"] == "FEW HEADS" and r["top5"][0]["head"] == 3 and r["necessary"] == [3], r["necessary"]
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(load(run), nb)
    R["checks"] = {"S_reproduces_layer1_L28": abs(R["S"] - 0.6014) < 0.01}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps({k: v for k, v in R.items() if k != "slope"}, indent=1))


if __name__ == "__main__":
    main()
