"""CS1 analysis (rule written 2026-11-25 before the GPU data): does matching the donor's imagined arm path shrink the
effect of swapping in another task's future?

    python scrub_analysis.py <out json> <n_boot> <unused> <sweep out dir>

Per unit: base chunk b, action-seed resample r, future knocked out h, and swaps from a path-matched other-task donor
(m) and a random other-task donor (x). Raw units: mean over the 32 steps of the L2 change in normalized actions.
  D_kind = mean_t |swap_kind - b|      floor = mean_t |r - b|      hidden = mean_t |h - b|
PRIMARY: paired D_matched - D_random over units, 95% CI by bootstrap over units: < 0 -> donors that imagine a similar
arm path change the actions less (the arm path is part of what is read); > 0 -> more; else no evidence.
Secondary: slope of D on the donor's imagined-path distance (cm),
pooled over both donors; D_matched - floor (> 0: a path-matched future still changes the actions).
"""
import json
import sys
from pathlib import Path

import numpy as np


def step_l2(a, b):
    return float(np.linalg.norm(a - b, axis=-1).mean())


def load(run):
    meta = {}
    for line in Path(run, "rows.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["experiment"] == "scrub":
            meta[r["unit_id"].replace("/", "__")] = r
    units = []
    for f in sorted(Path(run, "arrays").glob("*__scrub.npz")):
        key = f.name[: -len("__scrub.npz")]
        with np.load(f) as z:
            a = {k: z[k].astype(np.float64) for k in z.files}
        m = meta[key]
        units.append({"id": key, "b": a["base"], "floor": step_l2(a["resample"], a["base"]),
                      "hidden": step_l2(a["hidden"], a["base"]),
                      "matched": step_l2(a["matched__swap"], a["base"]), "random": step_l2(a["random__swap"], a["base"]),
                      "matched_cm": m["matched_path_cm"], "random_cm": m["random_path_cm"]})
    if not units:
        raise SystemExit(f"no scrub arrays under {run}")
    return units


def boot(fn, n, nb):
    rng = np.random.default_rng(0)
    reps = [fn(rng.integers(0, n, n)) for _ in range(nb)]
    return fn(np.arange(n)), [float(x) for x in np.quantile(reps, [0.025, 0.975])]


def analyze(units, nb):
    col = {k: np.array([u[k] for u in units], float) for k in ("floor", "hidden", "matched", "random", "matched_cm",
                                                               "random_cm")}
    n = len(units)
    est, ci = boot(lambda i: float((col["matched"][i] - col["random"][i]).mean()), n, nb)
    x = np.r_[col["matched_cm"], col["random_cm"]]
    y = np.r_[col["matched"], col["random"]]

    def slope(i):
        ii = np.r_[i, i + n]
        xs, ys = x[ii] - x[ii].mean(), y[ii] - y[ii].mean()
        return float((xs * ys).sum() / (xs * xs).sum())
    s_est, s_ci = boot(slope, n, nb)
    r_est, r_ci = boot(lambda i: float((col["matched"][i] - col["floor"][i]).mean()), n, nb)
    return {"units": n, "means": {k: float(v.mean()) for k, v in col.items()},
            "primary_matched_minus_random": {"est": est, "ci95": ci},
            "call": "path similarity shrinks the swap effect" if ci[1] < 0 else
                    "path-matched swaps change actions more" if ci[0] > 0 else "no evidence",
            "slope_per_cm": {"est": s_est, "ci95": s_ci},
            "matched_minus_floor": {"est": r_est, "ci95": r_ci}}


def selftest():
    rng = np.random.default_rng(0)
    units = []
    for u in range(100):
        mc, rc = rng.uniform(3, 7), rng.uniform(9, 16)
        units.append({"floor": 0.04, "hidden": 0.6, "matched": 0.05 * mc + 0.02 * rng.normal(),
                      "random": 0.05 * rc + 0.02 * rng.normal(), "matched_cm": mc, "random_cm": rc})
    R = analyze(units, 300)
    assert R["call"] == "path similarity shrinks the swap effect" and abs(R["slope_per_cm"]["est"] - 0.05) < 0.01, R
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(load(run), nb)
    out.write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
