"""ROT1 (pre-registered 2026-11-25 before any data): does the action expert execute an imagined ROTATION of the end
effector? Every follow test so far moved the arm in xyz. Rendered futures from the exact state: arm position held,
the end effector rotates at a constant command rate v in {0, 0.05, 0.1, 0.2} about z (yaw) and x (roll), gripper
held; injected at sigma 0.5 / 0.3, SP1's 40 scenes and seeds.

    python rot_analysis.py <out json> <n_boot> <unused> <sweep out dir>     (selftest: <out json> named "selftest")

Per scene, axis a, rate v: pol = sum over the 32 decoded commands of the rotation part (dims 3-5) along a; tgt = the
same for the scripted commands (= 32 v); vid = rotation of the render about a from the first to the last recorded
step (rad, from the end-effector quaternions, world frame).
TRACKABILITY GATE (per axis, means over scenes): the smallest positive rate must turn the render by >= 0.02 rad (else
the axis is dropped); each larger rate must give vid(v) / (v / v_min * vid(v_min)) in [0.8, 1.2] (else that rate is
dropped). v = 0 is always kept.
PRIMARY (sigma 0.5): slope of pol on tgt after centring both within (scene, axis), kept cells pooled; 95% bootstrap
over scenes. METRIC: CI inside [0.8, 1.2]. IGNORED: CI inside [-0.2, 0.2]. COMPRESSED: upper < 0.8 and lower > 0.
EXPANDED: lower > 1.2. Else INCONCLUSIVE.
Descriptive: slope per axis; sigma 0.3; translation leak = |sum xyz command(v) - sum xyz command(0)| per v (command
units); sigma 1 equals native (checked).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

AXES = {"rz": np.array([0, 0, 1.0]), "rx": np.array([1.0, 0, 0])}
VIS, LO, HI = 0.02, 0.8, 1.2


def rotvec(q0, q1):
    """World-frame rotation vector taking orientation q0 to q1 (quaternions x, y, z, w)."""
    def mat(q):
        x, y, z, w = q / np.linalg.norm(q)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    r = mat(q1) @ mat(q0).T
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if angle < 1e-8:
        return np.zeros(3)
    return angle / (2 * np.sin(angle)) * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


def load(run, sigma):
    rows = []
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            a = {k.replace("__", "/"): z[k] for k in z.files}
        for n in sorted({m.group(1) for k in a if (m := re.fullmatch(r"scripted/(rot_r[xz]_v[\d.]+)/s[\d.]+", k))}):
            ax, v = re.fullmatch(r"rot_(r[xz])_v([\d.]+)", n).groups()
            u, cmd = AXES[ax], a[f"scripted/{n}/s{sigma:g}"]
            q = a[f"quat/{n}"]
            rows.append({"scene": f.name.split("__")[0], "axis": ax, "v": float(v),
                         "pol": float(cmd[:, 3:6].sum(0) @ u), "xyz": cmd[:, :3].sum(0),
                         "tgt": float(a[f"target/scripted/{n}"][:, 3:6].sum(0) @ u),
                         "vid": float(rotvec(q[0], q[-1]) @ u),
                         "native": bool(np.array_equal(cmd, a["base"]))})
    if not rows:
        raise SystemExit(f"no rot units in {run}")
    return rows


def gate(rows):
    keep, info = set(), {}
    for ax in AXES:
        vs = sorted({r["v"] for r in rows if r["axis"] == ax})
        vid = {v: float(np.mean([r["vid"] for r in rows if r["axis"] == ax and r["v"] == v])) for v in vs}
        pos = [v for v in vs if v > 0]
        vmin = pos[0]
        visible = abs(vid[vmin]) >= VIS
        ratios = {v: vid[v] / (v / vmin * vid[vmin]) if vid[vmin] else float("nan") for v in pos}
        kept = [0.0] + [v for v in pos if visible and LO <= ratios[v] <= HI] if visible else []
        keep |= {(ax, v) for v in kept}
        info[ax] = {"vid_rad": vid, "ratio_to_linear": ratios, "visible": bool(visible), "kept_rates": kept}
    return keep, info


def slope(rows, keep, nb, axes):
    cells = [r for r in rows if (r["axis"], r["v"]) in keep and r["axis"] in axes]
    by = {}
    for r in cells:
        by.setdefault((r["scene"], r["axis"]), []).append(r)
    groups = [g for g in by.values() if len(g) >= 2]
    scenes = sorted({g[0]["scene"] for g in groups})

    def fit(ss):
        x, y = [], []
        for s in ss:
            for g in groups:
                if g[0]["scene"] == s:
                    t, p = np.array([r["tgt"] for r in g]), np.array([r["pol"] for r in g])
                    x.append(t - t.mean())
                    y.append(p - p.mean())
        x, y = np.concatenate(x), np.concatenate(y)
        return float((x * y).sum() / (x * x).sum())

    rng = np.random.default_rng(0)
    bs = [fit(rng.choice(scenes, len(scenes))) for _ in range(nb)]
    return {"est": fit(scenes), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "scenes": len(scenes), "cells": sum(len(g) for g in groups)}


def call(ci):
    lo, hi = ci
    if LO <= lo and hi <= HI:
        return "METRIC"
    if -0.2 <= lo and hi <= 0.2:
        return "IGNORED"
    if hi < LO and lo > 0:
        return "COMPRESSED"
    return "EXPANDED" if lo > HI else "INCONCLUSIVE"


def analyze(run, nb):
    R = {}
    for sigma in (0.5, 0.3):
        rows = load(run, sigma)
        keep, info = gate(rows)
        res = {"gate": info, "all": slope(rows, keep, nb, AXES)} | {ax: slope(rows, keep, nb, (ax,)) for ax in AXES
                                                                    if info[ax]["visible"]}
        leak = {}
        for ax in AXES:
            for v in sorted({r["v"] for r in rows if r["axis"] == ax and r["v"] > 0}):
                d = [np.linalg.norm(r["xyz"] - s["xyz"]) for r in rows if r["axis"] == ax and r["v"] == v
                     for s in rows if s["axis"] == ax and s["v"] == 0 and s["scene"] == r["scene"]]
                leak[f"{ax}_v{v:g}"] = float(np.mean(d))
        res["translation_leak"] = leak
        res["mean_pol_by_rate"] = {f"{ax}_v{v:g}": float(np.mean([r["pol"] for r in rows if r["axis"] == ax and r["v"] == v]))
                                   for ax in AXES for v in sorted({r["v"] for r in rows if r["axis"] == ax})}
        R[f"sigma{sigma:g}"] = res
    R["primary"] = R["sigma0.5"]["all"] | {"call": call(R["sigma0.5"]["all"]["ci95"])}
    R["check_sigma1_native"] = all(r["native"] for r in load(run, 1.0))
    return R


def selftest():
    rng = np.random.default_rng(1)
    for b, want in ((0.6, "COMPRESSED"), (1.0, "METRIC"), (0.0, "IGNORED")):
        rows = []
        for s in range(30):
            for ax in AXES:
                off = rng.normal(0, 1)
                for v in (0.0, 0.05, 0.1, 0.2):
                    rows.append({"scene": f"s{s}", "axis": ax, "v": v, "tgt": 32 * v, "vid": 1.0 * v,
                                 "pol": off + b * 32 * v + rng.normal(0, 0.1), "xyz": np.zeros(3), "native": True})
        keep, info = gate(rows)
        est = slope(rows, keep, 300, AXES)
        assert len(keep) == 8 and abs(est["est"] - b) < 0.05 and call(est["ci95"]) == want, (b, est, info)
    q0 = np.array([0, 0, 0, 1.0])
    assert np.allclose(rotvec(q0, np.array([0, 0, np.sin(0.15), np.cos(0.15)])), [0, 0, 0.3])
    print("selftest ok")


def main():
    if Path(sys.argv[1]).name == "selftest":
        return selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(run, nb)
    out.write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
