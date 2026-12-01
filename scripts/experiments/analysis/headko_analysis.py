"""HEADKO1 (pre-registered 2026-11-25 before any data): head 23 of read layer 28 pushes against an imagined offset
(C35). Does it cause the compression of imagined motion (C17: speed slope 0.74; C24: position 0.80)? SP1 speed renders
and JMP1 jump renders, injected as usual (full) and with one head of layer 28 given the still render's future K/V
(minus_h23; control heads: 2, which carries nothing, and 8, the largest carrier). Sigma 0.5, 40 scenes, SP1 seeds.

    python headko_analysis.py <out json> <n_boot> <unused> <HEADKO1 dir>

Speed slope as speed_analysis.py, position slope as loc_analysis.py, per variant; paired bootstrap over scenes;
delta = variant - full.
PRIMARY (head 23, speed): COMPRESSOR if delta CI lower > 0 and delta >= 0.1; NOT A COMPRESSOR if delta CI inside
+/-0.05; else INCONCLUSIVE. SECONDARY: head 23 position delta (same rule); head 2 NULL CONTROL if both deltas' CIs lie
inside +/-0.05; head 8 position delta < 0 (CI excludes 0). Checks: full speed = SP1 (0.742323), full position = JMP1
(0.803522).
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sa, la = _mod("speed_analysis"), _mod("loc_analysis")


def load(run):
    out = {}
    for f in sorted(Path(run, "arrays").glob("*__headko.npz")):
        with np.load(f) as z:
            out[f.name.split("__")[0]] = {k.replace("__", "/"): z[k] for k in z.files}
    if not out:
        raise SystemExit(f"no headko arrays under {run}")
    return out


def speed_rows(scenes, variant):
    rows = []
    for s, a in scenes.items():
        for k in a:
            m = re.fullmatch(rf"(p[yz])_v([\d.]+)/{variant}", k)
            if m:
                d, v = m.group(1), float(m.group(2))
                rows.append({"scene": s, "d": d, "v": v, "tgt": 32 * v, "pol": float(a[k][:, :3].sum(0) @ sa.DIRS[d])})
    return rows


def call(lo, hi, d, up_label, null_label):
    return up_label if lo > 0 and d >= 0.1 else null_label if -0.05 < lo and hi < 0.05 else "INCONCLUSIVE"


def analyze(scenes, nb):
    first = next(iter(scenes.values()))
    variants = sorted({k.split("/")[1] for k in first if "/" in k and k.split("/")[1].startswith(("full", "minus"))})
    jumps = sorted({k.split("/")[0] for k in first if k.startswith("jump_")})
    keys, rng = sorted(scenes), np.random.default_rng(0)
    rows = {v: speed_rows(scenes, v) for v in variants}

    def stats(sel):
        sub = [scenes[k] for k in sel]
        return {f"speed/{v}": sa.slope(rows[v], sel) for v in variants} | \
               {f"pos/{v}": la.slope(sub, jumps, v) for v in variants}
    est, reps = stats(keys), [stats(rng.choice(keys, len(keys))) for _ in range(nb)]
    ci = lambda f: np.quantile([f(r) for r in reps], [0.025, 0.975]).tolist()  # noqa: E731
    R = {"scenes": len(keys), "slopes": {k: {"est": v, "ci95": ci(lambda r, k=k: r[k])} for k, v in est.items()},
         "delta": {}}
    for v in variants:
        if v == "full":
            continue
        for kind in ("speed", "pos"):
            d = est[f"{kind}/{v}"] - est[f"{kind}/full"]
            lo, hi = ci(lambda r, kind=kind, v=v: r[f"{kind}/{v}"] - r[f"{kind}/full"])
            R["delta"][f"{kind}/{v}"] = {"est": d, "ci95": [lo, hi]}
    if "minus_h23" in variants:
        s, p = R["delta"]["speed/minus_h23"], R["delta"]["pos/minus_h23"]
        R["primary_h23_speed"] = call(*s["ci95"], s["est"], "COMPRESSOR", "NOT A COMPRESSOR")
        R["secondary_h23_position"] = call(*p["ci95"], p["est"], "COMPRESSOR", "NOT A COMPRESSOR")
    if "minus_h2" in variants:
        R["control_h2"] = "NULL CONTROL" if all(-0.05 < R["delta"][f"{k}/minus_h2"]["ci95"][0] and
                                                R["delta"][f"{k}/minus_h2"]["ci95"][1] < 0.05
                                                for k in ("speed", "pos")) else "PERTURBS"
    if "minus_h8" in variants:
        R["control_h8_position_drops"] = R["delta"]["pos/minus_h8"]["ci95"][1] < 0
    return R


def selftest():
    rng = np.random.default_rng(0)
    out = {}
    for i in range(40):
        a = {}
        for v, g_sp, g_pos in (("full", 0.74, 0.8), ("minus_h23", 0.9, 0.95), ("minus_h2", 0.74, 0.8),
                               ("minus_h8", 0.6, 0.5)):
            for d in ("pz", "py"):
                for sp in (0.1, 0.2, 0.3, 0.45):
                    c = np.zeros((32, 7))
                    c[:, :3] = sa.DIRS[d] * g_sp * sp + rng.normal(0, 0.005, 3)
                    a[f"{d}_v{sp:g}/{v}"] = c
            for n in ["jump_0"] + [f"jump_{d}{s}" for d in ("py", "ny") for s in (6, 12, 18)]:
                c = np.zeros((32, 7))
                c[:8, 1] = g_pos * la.ja.x_of(n) / 8 + rng.normal(0, 0.01)
                a[f"{n}/{v}"] = c
        out[f"s{i}"] = a
    r = analyze(out, 200)
    assert r["primary_h23_speed"] == "COMPRESSOR" and r["control_h2"] == "NULL CONTROL" and r["control_h8_position_drops"], r
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(load(run), nb)
    R["checks"] = {"full_speed_equals_sp1": abs(R["slopes"]["speed/full"]["est"] - 0.742323) < 1e-5,
                   "full_position_equals_jmp1": abs(R["slopes"]["pos/full"]["est"] - 0.803522) < 1e-5}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
