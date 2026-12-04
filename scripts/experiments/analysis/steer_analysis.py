"""STEER1 + MIX1 (pre-registered 2026-12-02, before the run): one sweep run with --experiment steer mix.

    python steer_analysis.py <out json> <n_boot> <unused> <sweep out dir>
    python steer_analysis.py selftest

Units: scene (task, init) x action seed; bootstrap over scenes (seeds of a scene together), stratified by task.
Chunk sums: s = sum over the 32 decoded commands of xyz (command units).

STEER1: does a frame-pooled future-V vector (motion render minus still render, averaged over each latent frame's
tokens and over training scenes of OTHER tasks, inits 0-1) move the arm in held-out scenes (inits 2-3) when added to
the still render's future V, with no picture?
  per direction d in {pz (z), py (y)}: R = s_d(d render) - s_d(still render)    (the render's effect, the ceiling)
  E(src, a) = s_d(still + a * delta_src) - s_d(still);  slope(src) = (E(src, 1) - E(src, -1)) / 2
  PRIMARY g = sum over units and both d of slope(lto) / sum of R.
    STEERABLE      lower CI > 0.5
    WEAK           lower CI > 0.1 (and not STEERABLE)
    NOT STEERABLE  CI inside [-0.1, 0.1]
    else INCONCLUSIVE
  GATE (else no call): for each d the mean R has lower CI > 0.
  SPECIFICITY (STEERABLE / WEAK become NONSPECIFIC): a norm-matched random direction moves the arm along d
  (g_rand lower CI > 0.1), or the lto vector moves the other axis at least half as much (|g_off| >= g / 2).
  DESCRIPTIVE: g(own) (this scene's own pooled vector: what pooling alone loses), V-only swap share of R, dose curve
  E(lto, a) / R over a, slopes on the native cache (raw units), training delta norms.

MIX1: do imagined motions add like vectors in K/V? The future K/V (kv) or V (v) of the pz render is interpolated
toward the py render by alpha at every read layer.
  PRIMARY dev = sum over units of |s(kv, 0.5) - (s(kv, 0) + s(kv, 1)) / 2| / sum of |s(kv, 1) - s(kv, 0)|  (xyz).
    LINEAR      upper CI < 0.1
    NONLINEAR   lower CI > 0.25
    else INCONCLUSIVE
  Picking one end at 0.5 gives 0.5; ignoring the second render gives 0.5.
  DESCRIPTIVE: projection p(alpha) = <s(alpha) - s(0), s(1) - s(0)> / |s(1) - s(0)|^2 for kv and v; dev for v;
  |s(kv, 0.5) - s(mid render)| / |s(1) - s(0)| (the midpoint mix vs the rendered midpoint motion).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

AXIS = {"pz_v0.3": 2, "py_v0.3": 1}
OFF = {"pz_v0.3": 1, "py_v0.3": 2}


def load(run, kind):
    """{unit id: {tag: [T, 7] decoded commands}}, {unit id: scene id}."""
    units, scene = {}, {}
    for f in sorted(Path(run, "arrays").glob(f"*__{kind}.npz")):
        with np.load(f) as z:
            uid = f.name[:-len(f"__{kind}.npz")]
            units[uid] = {k.replace("__", "/"): z[k] for k in z.files}
            scene[uid] = uid.rsplit("__a", 1)[0]
    return units, scene


def task_of(scene):
    return re.search(r"-t(\d+)-", scene).group(1)


def boot(units, scene, stat, nb, seed=0):
    """stat(list of unit ids) -> float; 95% CI by resampling scenes within task."""
    by_task = {}
    for u in units:
        by_task.setdefault(task_of(scene[u]), {}).setdefault(scene[u], []).append(u)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(nb):
        pick = []
        for scenes in by_task.values():
            keys = list(scenes)
            for i in rng.integers(0, len(keys), len(keys)):
                pick += scenes[keys[i]]
        reps.append(stat(pick))
    est = stat(list(units))
    lo, hi = np.quantile(reps, [0.025, 0.975]).tolist()
    return {"est": float(est), "ci95": [lo, hi]}


def s(a, axis):
    return float(a[:, :3].sum(0)[axis])


def steer(units, scene, nb):
    moving = sorted(AXIS)
    R = {(u, d): s(units[u][f"{d}/direct"], AXIS[d]) - s(units[u]["still/direct"], AXIS[d]) for u in units for d in moving}

    def eff(u, d, tag, axis):
        return s(units[u][f"{d}/{tag}"], axis) - s(units[u]["still/direct"], axis)

    def slope(u, d, src, axis=None):
        axis = AXIS[d] if axis is None else axis
        return (eff(u, d, f"{src}/a1", axis) - eff(u, d, f"{src}/a-1", axis)) / 2

    def g(src, off=False, dirs=moving):
        return lambda us: sum(slope(u, d, src, OFF[d] if off else None) for u in us for d in dirs) / \
            sum(R[(u, d)] for u in us for d in dirs)

    ids = list(units)
    prim, rand, off = boot(ids, scene, g("lto"), nb), boot(ids, scene, g("rand"), nb), boot(ids, scene, g("lto", True), nb)
    gate = {d: boot(ids, scene, lambda us, d=d: float(np.mean([R[(u, d)] for u in us])), nb) for d in moving}
    lo, hi = prim["ci95"]
    call = ("no call (gate failed)" if any(v["ci95"][0] <= 0 for v in gate.values()) else
            "STEERABLE" if lo > 0.5 else "WEAK" if lo > 0.1 else
            "NOT STEERABLE" if -0.1 <= lo and hi <= 0.1 else "INCONCLUSIVE")
    if call in ("STEERABLE", "WEAK") and (rand["ci95"][0] > 0.1 or abs(off["est"]) >= prim["est"] / 2):
        call = "NONSPECIFIC"
    alphas = sorted({float(m.group(1)) for k in units[ids[0]] if (m := re.fullmatch(r"py_v0\.3/lto/a(-?[\d.]+)", k))})
    dose = {f"{a:g}": sum(eff(u, d, f"lto/a{a:g}", AXIS[d]) for u in ids for d in moving) /
            sum(R[(u, d)] for u in ids for d in moving) for a in alphas}
    return {"units": len(ids), "scenes": len(set(scene.values())), "call": call, "primary_g_lto": prim,
            "gate_mean_R_units": gate, "g_rand": rand, "g_offaxis": off,
            "g_own": boot(ids, scene, g("own"), nb),
            "g_lto_by_dir": {d: boot(ids, scene, g("lto", dirs=[d]), nb) for d in moving},
            "v_swap_share": sum(eff(u, d, "v_swap", AXIS[d]) for u in ids for d in moving) /
            sum(R[(u, d)] for u in ids for d in moving),
            "dose_lto_over_R": dose,
            "native_slope_units": {src: float(np.mean([(eff(u, d, f"{src}/native_a1", AXIS[d]) -
                                                        eff(u, d, f"{src}/native_a-1", AXIS[d])) / 2
                                                       for u in ids for d in moving])) for src in ("lto", "own", "rand")},
            "mean_R_units": float(np.mean(list(R.values())))}


def mix(units, scene, nb):
    v = lambda u, tag: units[u][tag][:, :3].sum(0)  # noqa: E731

    def dev(comp, ref=None):
        def f(us):
            num = sum(np.linalg.norm(v(u, f"{comp}/a0.5") - ((v(u, f"{comp}/a0") + v(u, f"{comp}/a1")) / 2
                                                             if ref is None else v(u, ref))) for u in us)
            return num / sum(np.linalg.norm(v(u, f"{comp}/a1") - v(u, f"{comp}/a0")) for u in us)
        return f

    def proj(comp, a):
        def f(us):
            d = [v(u, f"{comp}/a1") - v(u, f"{comp}/a0") for u in us]
            return sum(float((v(u, f"{comp}/a{a:g}") - v(u, f"{comp}/a0")) @ x) for u, x in zip(us, d)) / \
                sum(float(x @ x) for x in d)
        return f

    ids = list(units)
    prim = boot(ids, scene, dev("kv"), nb)
    lo, hi = prim["ci95"]
    call = "LINEAR" if hi < 0.1 else "NONLINEAR" if lo > 0.25 else "INCONCLUSIVE"
    alphas = sorted({float(m.group(1)) for k in units[ids[0]] if (m := re.fullmatch(r"kv/a([\d.]+)", k))})
    return {"units": len(ids), "call": call, "primary_dev_kv": prim, "dev_v": boot(ids, scene, dev("v"), nb),
            "mid_mix_vs_mid_render": boot(ids, scene, dev("kv", "mid/direct"), nb),
            "projection": {c: {f"{a:g}": proj(c, a)(ids) for a in alphas} for c in ("kv", "v")},
            "mean_end_gap_units": float(np.mean([np.linalg.norm(v(u, "kv/a1") - v(u, "kv/a0")) for u in ids]))}


def selftest():
    rng = np.random.default_rng(0)
    T, alphas = 32, (-2, -1, -0.5, 0.5, 1, 2)

    def chunk(xyz):
        a = np.zeros((T, 7), np.float32)
        a[:, :3] = np.asarray(xyz) / T + rng.normal(0, 0.002, (T, 3))
        return a

    def steer_units(kind):
        units, scene = {}, {}
        for t in range(10):
            for init in (2, 3):
                sc = f"libero_goal-t{t}-s{init}"
                base = rng.normal(0, 1, 3)
                u = {"still/direct": chunk(base), "base": chunk(base)}
                for d, ax in AXIS.items():
                    r = np.zeros(3)
                    r[ax] = 7 + rng.normal(0, 0.5)
                    u[f"{d}/direct"], u[f"{d}/v_swap"] = chunk(base + r), chunk(base + 0.8 * r)
                    for src in ("lto", "own", "rand"):
                        for a in alphas + (-1, 1):
                            if kind == "steer":
                                gain = {"lto": 0.7, "own": 0.9, "rand": 0.0}[src]
                                e = gain * a * r
                            elif kind == "generic":          # any vector of this norm moves the arm along d
                                e = 0.7 * a * r
                            elif kind == "everywhere":       # moves both axes alike
                                e = 0.7 * a * (r + np.roll(r, {1: 1, 2: -1}[ax])) * (src != "rand")
                            else:
                                e = np.zeros(3)
                            e = e + rng.normal(0, 0.3, 3)
                            u[f"{d}/{src}/a{a:g}"] = chunk(base + e)
                            u[f"{d}/{src}/native_a{a:g}"] = chunk(base + e)
                if kind == "nogate":
                    for d in AXIS:
                        u[f"{d}/direct"] = chunk(base + rng.normal(0, 0.3, 3))
                units[f"{sc}__a1"], scene[f"{sc}__a1"] = u, sc
        return units, scene

    calls = {k: steer(*steer_units(k), 300)["call"] for k in ("steer", "generic", "everywhere", "null", "nogate")}
    assert calls == {"steer": "STEERABLE", "generic": "NONSPECIFIC", "everywhere": "NONSPECIFIC",
                     "null": "NOT STEERABLE", "nogate": "no call (gate failed)"}, calls

    def mix_units(kind):
        units, scene = {}, {}
        for t in range(10):
            for init in range(4):
                sc = f"libero_goal-t{t}-s{init}"
                A, B = np.array([0, 0, 8.0]) + rng.normal(0, 0.5, 3), np.array([0, 8.0, 0]) + rng.normal(0, 0.5, 3)
                u = {"mid/direct": chunk((A + B) / 2)}
                for comp in ("kv", "v"):
                    for a in (0, 0.25, 0.5, 0.75, 1):
                        x = (1 - a) * A + a * B if kind == "linear" else (A if a < 0.5 or (a == 0.5 and t % 2) else B)
                        u[f"{comp}/a{a:g}"] = chunk(x + (rng.normal(0, 0.1, 3) if 0 < a < 1 else 0))
                units[f"{sc}__a1"], scene[f"{sc}__a1"] = u, sc
        return units, scene

    assert mix(*mix_units("linear"), 300)["call"] == "LINEAR"
    assert mix(*mix_units("pick"), 300)["call"] == "NONLINEAR"
    print("selftest ok", calls)


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    out, nb, run = sys.argv[1], int(sys.argv[2]), sys.argv[4]
    res = {"steer": steer(*load(run, "steer"), nb), "mix": mix(*load(run, "mix"), nb)}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["call"], v.get("primary_g_lto", v.get("primary_dev_kv"))) for k, v in res.items()}))


if __name__ == "__main__":
    main()
