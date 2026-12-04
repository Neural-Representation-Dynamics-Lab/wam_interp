"""Post hoc (2026-11-23, after the red-team review): the stage 2 plan-weight fit at +32 with predictors other than the
imagination, to see whether "follows its own plan" is specific to the imagination or a property of the two targets.

    python replan_placebo.py <out json> <n_boot> <n_perm> <run dir: replan 8> <fork dir of that run>

A predictor that tracks only the motion both futures share gets alpha / beta = Var(exec - shared) / Var(full - shared),
whatever it is, so compare share = alpha / (alpha + beta) across predictors (cmd is in controller units, so only its
share is comparable). Subsets: all chunks, the first forecast (t = 0) and later forecasts (t > 0).
Uses replan_stage2.py (frozen 9f3d2a7e806a9707) unchanged; img on all chunks must reproduce its primary.
"""
import json
import sys
from pathlib import Path

import numpy as np

import replan_stage2 as S
import wam_interp.experiments.traj as T

PREDS = ("img", "sib", "cmd", "alt", "fc", "nearest", "velocity", "real")
KEYS = ("task", "t", "s_eef", "ep")


def own_plan(r, fork):
    """Fork displacement [M, H, 3] of each chunk's own 32-step plan (as in replan_stage2.main)."""
    ids, offs = np.array([r["episodes"][e] for e in r["ep"]]), [int(o) for o in r["offs"]]
    full, cache = np.full_like(r["act"], np.nan), {}
    for i, (q, t) in enumerate(zip(ids, r["t"])):
        if q not in cache:
            with np.load(fork / f"{q}.npz") as f:
                cache[q] = (f["t"], f["full"])
        ft, fp = cache[q]
        (j,) = np.flatnonzero(ft == t)
        full[i] = fp[j, offs] - r["s_eef"][i]
    return full


def fit(r, pred, ex, fu, idx, nb, maps):
    """Plan weights of one predictor (displacement [M, 3]) on chunks idx, plus share = alpha / (alpha + beta)."""
    sub = {k: r[k][idx] for k in KEYS}
    s0, task, t = sub["s_eef"], sub["task"], sub["t"]
    sub |= {"real_abs": r["real"][idx, -1] + s0, "img_disp": pred[idx]}
    im, e, f = pred[idx] + s0, ex[idx], fu[idx]
    out = S.plan_weights(sub, im, e, f, nb, maps)
    ok = np.isfinite(im).all(1) & np.isfinite(e).all(1) & np.isfinite(f).all(1)
    nanify = lambda x: np.where(ok[:, None], x, np.nan)  # noqa: E731
    y, d, w = (S.centered(nanify(x), task, t) for x in (im - e, f - e, e - s0))

    def share(i):
        a, b = S.weights(y, d, w, i)
        return a / (a + b)
    out["share"] = S.strat_boot(share, sub["ep"], task, nb)
    out["n"] = int(ok.sum())
    out["loto_contrast"] = {int(q): float(np.subtract(*S.weights(y, d, w, np.flatnonzero(task != q))))
                            for q in np.unique(task)}
    return out


def main():
    out_path, nb, n_perm, run, fork = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), \
        Path(sys.argv[5])
    r = T.analyze(T.load_episodes(run), n_folds=5, lams_rel=S.LAMS)
    k = len(r["offs"]) - 1                                                # +32
    s0 = r["s_eef"]
    ex, fu = r["act"][:, k] + s0, own_plan(r, fork)[:, k] + s0
    subsets = {"all": np.arange(len(ex)), "t0": np.flatnonzero(r["t"] == 0), "t_gt0": np.flatnonzero(r["t"] > 0)}
    R = {"run": str(run), "fork": str(fork), "h": int(r["offs"][k]), "fits": {}}
    for name, idx in subsets.items():
        maps = S.perm_maps(r["task"][idx], r["t"][idx], n_perm)
        for p in PREDS:
            if p == "velocity" and name == "t0":                         # undefined at t = 0
                continue
            R["fits"][f"{name}/{p}"] = fit(r, r[p][:, k], ex, fu, idx, nb, maps)
            x = R["fits"][f"{name}/{p}"]
            print(name, p, "n", x["n"], "alpha %.3f beta %.3f share %.3f %s contrast %.3f %s" % (
                x["alpha"]["est"], x["beta"]["est"], x["share"]["est"], np.round(x["share"]["ci95"], 3),
                x["contrast"]["est"], np.round(x["contrast"]["ci95"], 3)), flush=True)
    out_path.write_text(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
