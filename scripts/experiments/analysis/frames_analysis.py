"""P1 (queue, pre-stated 2026-11-25 before any data): which imagined frame drives which action step?

    python frames_analysis.py <out json> <n_boot> <unused> <sweep out dir>

Per unit (scene = task x start, one action seed): base chunk b, action-seed resample r, and swaps where the layout
donor (same task, next start) replaces only future latent frame k's K/V at every read layer (k = 1..F), plus the
whole future and the current frame. Raw units: normalized actions (32 steps x 7 dims).
  D_k[j] = |swap_k[j] - b[j]|_2      floor[j] = |r[j] - b[j]|_2
  center_k = sum_j j D_k[j] / sum_j D_k[j]   (steps 0..31; where in the chunk frame k acts)
PRIMARY: slope of center_k against k (pooled least squares over units and k). 95% CI (bootstrap over scenes) > 0 ->
  later imagined frames drive later action steps (time-ordered reading); < 0 -> reversed; else not time-localized.
Descriptive: the mean D_k[j] map, its peak step per k, each frame's mean D_k against the seed floor and the
whole-future swap, and the sum over single frames against the whole-future swap (additivity).
"""
import json
import sys
from pathlib import Path

import numpy as np


def load(run):
    units = []
    for f in sorted(Path(run, "arrays").glob("*__frames.npz")):
        with np.load(f) as z:
            ks = sorted(int(k[len("swap__frame"):]) for k in z.files if k.startswith("swap__frame"))
            units.append({"id": f.name.split("__")[0], "b": z["base"].astype(np.float64),
                          "r": z["resample"].astype(np.float64), "future": z["swap__future"].astype(np.float64),
                          "first": z["swap__first_frame"].astype(np.float64),
                          "frames": np.stack([z[f"swap__frame{k}"] for k in ks]).astype(np.float64), "ks": ks})
    if not units:
        raise SystemExit(f"no frames arrays under {run}")
    return units


def maps(units):
    D = np.stack([np.linalg.norm(u["frames"] - u["b"][None], axis=-1) for u in units])        # [U, K, J]
    floor = np.stack([np.linalg.norm(u["r"] - u["b"], axis=-1) for u in units])               # [U, J]
    full = np.stack([np.linalg.norm(u["future"] - u["b"], axis=-1) for u in units])           # [U, J]
    first = np.stack([np.linalg.norm(u["first"] - u["b"], axis=-1) for u in units])           # [U, J]
    return D, floor, full, first


def slope(D, ks, idx):
    j = np.arange(D.shape[-1])
    center = (D[idx] * j).sum(-1) / D[idx].sum(-1)                                            # [n, K]
    x = np.broadcast_to(np.asarray(ks, float), center.shape).ravel()
    y = center.ravel()
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def analyze(units, nb):
    ks = units[0]["ks"]
    D, floor, full, first = maps(units)
    n = len(units)
    rng = np.random.default_rng(0)
    reps = [slope(D, ks, rng.integers(0, n, n)) for _ in range(nb)]
    est = slope(D, ks, np.arange(n))
    lo, hi = np.quantile(reps, [0.025, 0.975])
    mean_map = D.mean(0)                                                                       # [K, J]
    j = np.arange(D.shape[-1])
    return {"units": n, "frames": ks, "steps": int(D.shape[-1]),
            "primary_slope_steps_per_frame": {"est": est, "ci95": [float(lo), float(hi)]},
            "call": "time-ordered" if lo > 0 else "reversed" if hi < 0 else "not time-localized",
            "center_per_frame": ((mean_map * j).sum(-1) / mean_map.sum(-1)).tolist(),
            "peak_step_per_frame": mean_map.argmax(-1).tolist(),
            "mean_change_per_frame": D.mean((0, 2)).tolist(),
            "seed_floor_mean": float(floor.mean()), "whole_future_mean": float(full.mean()),
            "current_frame_mean": float(first.mean()), "sum_of_single_frames_mean": float(D.sum(1).mean()),
            "map": mean_map.tolist(), "floor_by_step": floor.mean(0).tolist(), "future_by_step": full.mean(0).tolist()}


def selftest():
    rng = np.random.default_rng(1)

    def fake(kind):
        out = []
        for u in range(60):
            b = rng.normal(size=(32, 7))
            frames = []
            for k in range(1, 9):
                bump = np.exp(-0.5 * ((np.arange(32) - (4 * k - 2)) / 2.0) ** 2) if kind == "diag" else \
                    np.full(32, 0.3) if kind == "flat" else (np.full(32, 1.0) if k == 8 else np.zeros(32))
                frames.append(b + (bump[:, None] + 0.05) * rng.normal(size=(32, 7)))
            out.append({"id": f"u{u}", "b": b, "r": b + 0.05 * rng.normal(size=b.shape), "future": b + rng.normal(size=b.shape),
                        "first": b + 0.05 * rng.normal(size=b.shape), "frames": np.stack(frames), "ks": list(range(1, 9))})
        return out
    diag, flat, last = (analyze(fake(k), 200) for k in ("diag", "flat", "last"))
    # planted peaks 4 steps apart; the seed-noise floor pulls each center toward the middle, so expect ~3
    assert diag["call"] == "time-ordered" and 2 < diag["primary_slope_steps_per_frame"]["est"] < 4.5, \
        diag["primary_slope_steps_per_frame"]
    assert flat["call"] == "not time-localized", flat["primary_slope_steps_per_frame"]
    assert last["call"] == "not time-localized" and np.argmax(last["mean_change_per_frame"]) == 7
    print("selftest ok: diag", round(diag["primary_slope_steps_per_frame"]["est"], 2), "flat",
          round(flat["primary_slope_steps_per_frame"]["est"], 2), "last", round(last["primary_slope_steps_per_frame"]["est"], 2),
          flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(load(run), nb)
    out.write_text(json.dumps(R, indent=2))
    print(json.dumps({k: v for k, v in R.items() if k not in ("map", "floor_by_step", "future_by_step")}, indent=1))


if __name__ == "__main__":
    main()
