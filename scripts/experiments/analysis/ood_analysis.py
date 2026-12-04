"""O1 (pre-stated 2026-11-25 before any data): do actions follow a perfectly rendered future of a motion no task makes?

    python ood_analysis.py <out json> <n_boot> <unused> <sweep out dir>

Per unit (scene x action seed): base chunk b, the commands s that produced each injected video (scripted straight
motions, or another instruction's executed chunk for the in-distribution donors), and the chunk c with that video
injected as the future at sigma. All in environment commands; position dims (xyz) only.
  T = sum_t <c_t - b_t, s_t - b_t> / sum_t |s_t - b_t|^2     (0 = ignores the injected future, 1 = executes it)
PRIMARY (sigma 0.5): mean T over scripted motions, 95% CI over scenes > 0 -> actions follow perfectly rendered OOD
  futures. Paired difference T_scripted - T_donor: CI > 0 more, < 0 less, 90% CI inside +/-0.05 -> same as
  in-distribution futures, else inconclusive.
Descriptive: T by sigma and by direction; commanded displacement along each scripted direction (command units).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

XYZ = slice(0, 3)
SESOI = 0.05


def follow(c, b, s):
    d = (s - b)[:, XYZ]
    return float(((c - b)[:, XYZ] * d).sum() / (d * d).sum())


def load(run):
    units = []
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            a = {k.replace("__", "/"): z[k].astype(np.float64) for k in z.files}
        units.append({"scene": f.name.split("__")[0], "a": a})
    if not units:
        raise SystemExit(f"no scripted arrays under {run}")
    return units


def table(units):
    """T[kind][sigma] -> [U] (mean over that kind's sources), and per scripted direction."""
    by, per_dir = defaultdict(list), defaultdict(list)
    for u in units:
        a, acc = u["a"], defaultdict(list)
        for key in a:
            m = re.fullmatch(r"(scripted|donor)/(\w+)/s([\d.]+)", key)
            if not m:
                continue
            kind, name, sigma = m.group(1), m.group(2), float(m.group(3))
            t = follow(a[key], a["base"], a[f"target/{kind}/{name}"])
            acc[(kind, sigma)].append(t)
            if kind == "scripted":
                per_dir[(name, sigma)].append(t)
        for k, v in acc.items():
            by[k].append(float(np.mean(v)))
    return {k: np.asarray(v) for k, v in by.items()}, {k: float(np.mean(v)) for k, v in per_dir.items()}


def ci(x, nb, level=0.95, seed=0):
    rng = np.random.default_rng(seed)
    reps = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(nb)]
    lo, hi = np.quantile(reps, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"est": float(x.mean()), "ci": [float(lo), float(hi)], "level": level}


def analyze(units, nb):
    by, per_dir = table(units)
    sigmas = sorted({s for _, s in by})
    R = {"units": len(units), "scenes": len({u["scene"] for u in units}),
         "T": {f"{k}@{s:g}": ci(by[(k, s)], nb) for (k, s) in sorted(by)},
         "per_direction": {f"{n}@{s:g}": v for (n, s), v in sorted(per_dir.items())}}
    p_s, p_d = by[("scripted", 0.5)], by[("donor", 0.5)]
    prim = ci(p_s, nb)
    diff, diff90 = ci(p_s - p_d, nb), ci(p_s - p_d, nb, 0.90)
    same = -SESOI < diff90["ci"][0] and diff90["ci"][1] < SESOI
    R["primary"] = {"T_scripted": prim, "T_donor": ci(p_d, nb), "diff": diff, "diff90": diff90,
                    "follows_ood": prim["ci"][0] > 0,
                    "vs_in_distribution": "more" if diff["ci"][0] > 0 else "less" if diff["ci"][1] < 0
                    else "same" if same else "inconclusive"}
    R["sigmas"] = sigmas
    return R


def selftest():
    rng = np.random.default_rng(0)
    units = []
    for u in range(40):
        b = rng.normal(0, 0.2, (32, 7))
        a = {"base": b}
        for kind, names, f in (("scripted", ("px", "py"), 0.6), ("donor", ("p1",), 0.6)):
            for n in names:
                s = b + rng.normal(0, 0.3, (32, 7))
                a[f"target/{kind}/{n}"] = s
                for sigma in (0.5, 1.0):
                    g = f if sigma < 1 else 0.0
                    a[f"{kind}/{n}/s{sigma:g}"] = b + g * (s - b) + rng.normal(0, 0.02, (32, 7))
        units.append({"scene": f"t{u % 10}-s{u // 10}", "a": a})
    R = analyze(units, 300)
    assert abs(R["primary"]["T_scripted"]["est"] - 0.6) < 0.03 and R["primary"]["follows_ood"], R["primary"]
    assert R["primary"]["vs_in_distribution"] == "same", R["primary"]
    assert abs(R["T"]["scripted@1"]["est"]) < 0.03
    print("selftest ok", round(R["primary"]["T_scripted"]["est"], 3), R["primary"]["vs_in_distribution"], flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(load(run), nb)
    out.write_text(json.dumps(R, indent=2))
    print(json.dumps({k: R[k] for k in ("units", "scenes", "primary")}, indent=1))


if __name__ == "__main__":
    main()
