"""G2T (pre-stated 2026-11-25 before data): does the action expert read WHEN an imagined event happens, finer than one
latent frame (16 steps)? Injected futures (real renders): the arm stays still and the gripper closes at step k in
{8, 16, 24} of the 32-step future.

    python grip_analysis.py <out json> <n_boot> <unused> <sweep out dir>

switch = first step t where the policy's decoded gripper command is > 0 (closed); NaN if it never closes.
PRIMARY (sigma 0.5): least-squares slope of switch on k over units that switch for every k, 95% CI by bootstrap over
scenes. CI > 0 -> the event's timing is read (1 = exact). Descriptive: mean |switch - k|; switch rate per k; native
switch; whether switches cluster at the frame boundary (16) regardless of k (frame-level reading only).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np


def switch(c):
    idx = np.flatnonzero(np.asarray(c)[:, 6] > 0)
    return float(idx[0]) if len(idx) else float("nan")


def load(run, sigma):
    rows = []
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            a = {k.replace("__", "/"): z[k] for k in z.files}
        ks = sorted(int(m.group(1)) for k in a if (m := re.fullmatch(rf"scripted/grip(\d+)/s{sigma:g}", k)))
        if ks:
            rows.append({"scene": f.name.split("__")[0], "native": switch(a["base"]),
                         "switch": {k: switch(a[f"scripted/grip{k}/s{sigma:g}"]) for k in ks}})
    if not rows:
        raise SystemExit(f"no grip arrays at sigma {sigma} under {run}")
    return rows


def analyze(rows, nb):
    ks = sorted(rows[0]["switch"])
    full = [r for r in rows if all(np.isfinite(r["switch"][k]) for k in ks)]
    x = np.array([[k for k in ks] for _ in full], float)
    y = np.array([[r["switch"][k] for k in ks] for r in full], float)

    def slope(i):
        xs, ys = x[i].ravel() - x[i].mean(), y[i].ravel() - y[i].mean()
        return float((xs * ys).sum() / (xs * xs).sum())
    rng = np.random.default_rng(0)
    reps = [slope(rng.integers(0, len(full), len(full))) for _ in range(nb)] if full else []
    lo, hi = (np.quantile(reps, [0.025, 0.975]).tolist() if reps else [float("nan")] * 2)
    return {"units": len(rows), "units_switching_for_all_k": len(full), "k": ks,
            "slope": {"est": slope(np.arange(len(full))) if full else float("nan"), "ci95": [lo, hi]},
            "call": "timing read" if full and lo > 0 else "no evidence",
            "mean_switch_by_k": {k: float(np.nanmean([r["switch"][k] for r in rows])) for k in ks},
            "switch_rate_by_k": {k: float(np.mean([np.isfinite(r["switch"][k]) for r in rows])) for k in ks},
            "mean_abs_error_by_k": {k: float(np.nanmean([abs(r["switch"][k] - k) for r in rows])) for k in ks},
            "native_switch_rate": float(np.mean([np.isfinite(r["native"]) for r in rows]))}


def selftest():
    rng = np.random.default_rng(0)
    rows = [{"scene": f"s{i}", "native": float("nan"),
             "switch": {k: float(k + rng.integers(-2, 3)) for k in (8, 16, 24)}} for i in range(40)]
    R = analyze(rows, 200)
    assert R["call"] == "timing read" and abs(R["slope"]["est"] - 1) < 0.1, R
    rows = [{"scene": f"s{i}", "native": float("nan"), "switch": {k: 16.0 + rng.integers(-1, 2) for k in (8, 16, 24)}}
            for i in range(40)]
    assert analyze(rows, 200)["call"] == "no evidence"
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    with np.load(next(Path(run, "arrays").glob("*__scripted.npz"))) as z:
        present = {float(m.group(1)) for k in z.files if (m := re.fullmatch(r"scripted__grip\d+__s([\d.]+)", k))}
    R = {f"sigma{s:g}": analyze(load(run, s), nb) for s in (0.5, 0.3) if s in present}
    out.write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
