"""CAM1 (pre-registered 2026-11-25 before any data): which imagined camera does the action expert execute? SP1's
rendered straight motions (pz, py x speeds) injected three ways at sigma 0.5: both cameras moving (full = SP1), only
the agentview moving (wrist from a still render of the same state), only the wrist moving.

    python cam_analysis.py <out json> <n_boot> <unused> <CAM1 dir> <SP1 dir>

Slope as speed_analysis.py (policy displacement along the motion on scripted displacement, centred within scene x
direction), on the speeds that pass the full render's frozen trackability gate. Paired bootstrap over scenes.
Per camera c: READ if the slope CI lies above 0 and the estimate is >= 0.2; NOT READ if the CI lies inside +/-0.1;
else INCONCLUSIVE. DOMINANCE: wrist - agent slope, CI above 0 -> wrist dominates, below 0 -> agentview dominates,
else neither. Descriptive: agent + wrist - full (additivity); sigma 0.3. Checks: full slope reproduces SP1 (17515,
same seeds, renders and GPU type) to 1e-6; sigma 1 equals native for every variant.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("speed_analysis", Path(__file__).with_name("speed_analysis.py"))
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)
VARIANTS = {"full": "", "agent": "@agent", "wrist": "@wrist"}
READ, NULL = 0.2, 0.1


def load(run, sigma):
    """variant -> rows as speed_analysis.load (pol, tgt, vid of the moving render, native flag)."""
    out = {k: [] for k in VARIANTS}
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            a = {k.replace("__", "/"): z[k] for k in z.files}
        for n in sorted({m.group(1) for k in a if (m := re.fullmatch(r"scripted/(p[yz]_v[\d.]+)/s[\d.]+", k))}):
            d, v = n.split("_v")
            u, e = sa.DIRS[d], a[f"eef/{n}"]
            for var, suf in VARIANTS.items():
                c = a[f"scripted/{n}{suf}/s{sigma:g}"]
                out[var].append({"scene": f.name.split("__")[0], "d": d, "v": float(v),
                                 "pol": float(c[:, :3].sum(0) @ u), "tgt": float(a[f"target/scripted/{n}"][:, :3].sum(0) @ u),
                                 "vid": float(100 * (e[-1] - e[0]) @ u), "native": bool(np.array_equal(c, a["base"]))})
    if not out["full"]:
        raise SystemExit(f"no speed arrays under {run}")
    return out


def analyze(rows, keep, nb):
    rows = {k: [r for r in v if r["v"] in keep[r["d"]]["kept"]] for k, v in rows.items()}
    scenes = sorted({r["scene"] for r in rows["full"]})
    rng = np.random.default_rng(0)
    reps = []
    for _ in range(nb):
        s = rng.choice(scenes, len(scenes))
        reps.append({k: sa.slope(v, s) for k, v in rows.items()})
    est = {k: sa.slope(v, scenes) for k, v in rows.items()}
    ci = lambda f: np.quantile([f(r) for r in reps], [0.025, 0.975]).tolist()  # noqa: E731
    res = {"scenes": len(scenes), "slope": {}}
    for c in VARIANTS:
        lo, hi = ci(lambda r, c=c: r[c])
        call = "READ" if lo > 0 and est[c] >= READ else "NOT READ" if -NULL < lo and hi < NULL else "INCONCLUSIVE"
        res["slope"][c] = {"est": est[c], "ci95": [lo, hi], "call": call if c != "full" else None}
    lo, hi = ci(lambda r: r["wrist"] - r["agent"])
    res["wrist_minus_agent"] = {"est": est["wrist"] - est["agent"], "ci95": [lo, hi],
                                "call": "WRIST" if lo > 0 else "AGENT" if hi < 0 else "NEITHER"}
    res["additivity"] = {"est": est["agent"] + est["wrist"] - est["full"],
                         "ci95": ci(lambda r: r["agent"] + r["wrist"] - r["full"])}
    return res


def selftest():
    rng = np.random.default_rng(0)
    rows = {k: [] for k in VARIANTS}
    for i in range(40):
        for d in sa.DIRS:
            for v in (0.1, 0.2, 0.3, 0.45):
                tgt = 32 * v
                for k, g in (("full", 0.7), ("agent", 0.05), ("wrist", 0.6)):
                    rows[k].append({"scene": f"s{i}", "d": d, "v": v, "tgt": tgt, "vid": 23 * v,
                                    "pol": g * tgt + rng.normal(0, 0.3), "native": False})
    r = analyze(rows, sa.gate(rows["full"]), 300)
    assert r["slope"]["wrist"]["call"] == "READ" and r["slope"]["agent"]["call"] == "NOT READ"
    assert r["wrist_minus_agent"]["call"] == "WRIST"
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run, sp1 = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
    r5 = load(run, 0.5)
    keep = sa.gate(r5["full"])
    s5 = sa.load(sp1, 0.5)
    sp1_slope = sa.slope([r for r in s5 if r["v"] in keep[r["d"]]["kept"]], sorted({r["scene"] for r in s5}))
    R = {"gate": keep, "sigma0.5": analyze(r5, keep, nb), "sigma0.3": analyze(load(run, 0.3), keep, nb),
         "sigma1_equals_native": all(r["native"] for v in load(run, 1.0).values() for r in v)}
    R["full_reproduces_sp1"] = {"cam1": R["sigma0.5"]["slope"]["full"]["est"], "sp1": sp1_slope,
                                "ok": abs(R["sigma0.5"]["slope"]["full"]["est"] - sp1_slope) <= 1e-6}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
