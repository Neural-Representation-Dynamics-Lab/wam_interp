"""CF1 (pre-registered 2026-11-25 before any data): when the two imagined cameras contradict each other, how does the
action expert combine them? Sideways renders at SP1's speeds; fight cells: the agentview from the +y render and the
wrist view from the -y render (and the reverse), sigma 0.5, 40 scenes (same scenes and seeds as CAM1).

    python cf_analysis.py <out json> <n_boot> <unused> <CF1 dir> <CAM1 dir>

pol = sum of the policy's 32 xyz commands along +y; x = the agentview's scripted displacement along +y (+-32 v).
Slopes centred within scene as speed_analysis.py, paired bootstrap over scenes across both runs.
PRIMARY: fight slope s_f. Additive prediction p = a - w, with a / w = CAM1's agent-only / wrist-only slopes of the +y
motion. ADDITIVE: 95% CI of s_f - p inside +/-0.1. NON-ADDITIVE: CI excludes 0 and |s_f - p| >= 0.1. Else
INCONCLUSIVE. Descriptive: s_f against the winner-take-all values (-w: wrist wins, +a: agentview wins) and 0
(cancel); sigma 0.3; both-camera slope of the +-y renders. Checks: sigma 1 = native; the +y both-camera cells equal
CAM1's exactly (same seeds); the -y renders pass the trackability gate.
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
Y, TOL = np.array([0, 1.0, 0]), 0.1


def arrays(run):
    out = {}
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            out[f.name.split("__")[0]] = {k.replace("__", "/"): z[k] for k in z.files}
    return out


def rows(arr, cells, sigma):
    """cells: [(name, target name)] -> rows with d = "py" so slopes centre within scene over all of them."""
    return [{"scene": s, "d": "py", "v": float(n.split("_v")[1].split("@")[0]),
             "pol": float(a[f"scripted/{n}/s{sigma:g}"][:, :3].sum(0) @ Y),
             "tgt": float(a[f"target/scripted/{t}"][:, :3].sum(0) @ Y)} for s, a in arr.items() for n, t in cells]


def analyze(fight, cam, speeds, sigma, nb):
    sets = {"fight": rows(fight, [(f"{d}_v{v:g}@fight", f"{d}_v{v:g}") for v in speeds for d in ("py", "ny")], sigma),
            "both": rows(fight, [(f"{d}_v{v:g}", f"{d}_v{v:g}") for v in speeds for d in ("py", "ny")], sigma),
            "a": rows(cam, [(f"py_v{v:g}@agent", f"py_v{v:g}") for v in speeds], sigma),
            "w": rows(cam, [(f"py_v{v:g}@wrist", f"py_v{v:g}") for v in speeds], sigma)}
    scenes = sorted(fight)
    if sorted(cam) != scenes:
        raise ValueError("CF1 and CAM1 scenes differ")
    est = {k: sa.slope(v, scenes) for k, v in sets.items()}
    rng = np.random.default_rng(0)
    reps = []
    for _ in range(nb):
        s = rng.choice(scenes, len(scenes))
        reps.append({k: sa.slope(v, s) for k, v in sets.items()})
    ci = lambda f: np.quantile([f(r) for r in reps], [0.025, 0.975]).tolist()  # noqa: E731
    d_est = est["fight"] - (est["a"] - est["w"])
    lo, hi = ci(lambda r: r["fight"] - (r["a"] - r["w"]))
    call = ("ADDITIVE" if -TOL < lo and hi < TOL else "NON-ADDITIVE" if (lo > 0 or hi < 0) and abs(d_est) >= TOL
            else "INCONCLUSIVE")
    return {"slopes": {k: {"est": est[k], "ci95": ci(lambda r, k=k: r[k])} for k in sets},
            "additive_prediction": est["a"] - est["w"], "fight_minus_prediction": {"est": d_est, "ci95": [lo, hi]},
            "call": call, "winner_take_all": {"wrist": -est["w"], "agent": est["a"]}, "scenes": len(scenes)}


def selftest():
    rng = np.random.default_rng(0)

    def fake(gain):
        out = {}
        for i in range(40):
            a = {}
            for v in (0.1, 0.2, 0.3, 0.45):
                for d, sgn in (("py", 1), ("ny", -1)):
                    t = np.zeros((32, 7))
                    t[:, 1] = sgn * v
                    a[f"target/scripted/{d}_v{v:g}"] = t
                    for name, g in gain(d).items():
                        c = np.zeros((32, 7))
                        c[:, 1] = g * sgn * v + rng.normal(0, 0.01)
                        a[f"scripted/{d}_v{v:g}{name}/s0.5"] = c
            out[f"s{i}"] = a
        return out
    cam = fake(lambda d: {"@agent": 0.3, "@wrist": 0.4})
    add = analyze(fake(lambda d: {"@fight": -0.1, "": 0.75}), cam, (0.1, 0.2, 0.3, 0.45), 0.5, 200)
    wta = analyze(fake(lambda d: {"@fight": -0.4, "": 0.75}), cam, (0.1, 0.2, 0.3, 0.45), 0.5, 200)
    assert add["call"] == "ADDITIVE" and wta["call"] == "NON-ADDITIVE", (add["call"], wta["call"])
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run, cam_run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
    fight, cam = arrays(run), arrays(cam_run)
    speeds = sorted({float(m.group(1)) for a in fight.values() for k in a
                     if (m := re.fullmatch(r"target/scripted/ny_v([\d.]+)", k))})
    ny_vid = {v: np.mean([100 * (a[f"eef/ny_v{v:g}"][-1] - a[f"eef/ny_v{v:g}"][0]) @ -Y for a in fight.values()])
              for v in speeds}
    gate = {v: ny_vid[v] / (v / speeds[0] * ny_vid[speeds[0]]) for v in speeds}
    same = all(np.array_equal(fight[s][f"scripted/py_v{v:g}/s0.5"], cam[s][f"scripted/py_v{v:g}/s0.5"])
               for s in fight for v in speeds)
    native = all(np.array_equal(a[k], a["base"]) for a in fight.values() for k in a
                 if k.startswith("scripted/") and k.endswith("/s1"))
    R = {"checks": {"sigma1_equals_native": native, "py_cells_equal_cam1": same, "ny_vid_cm": ny_vid,
                    "ny_linearity": gate, "ny_gate_pass": all(0.8 <= g <= 1.2 for g in gate.values())},
         "sigma0.5": analyze(fight, cam, speeds, 0.5, nb), "sigma0.3": analyze(fight, cam, speeds, 0.3, nb)}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
