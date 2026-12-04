"""Post hoc (2026-11-23, user: "double check algorithms"): independent re-implementation of the stage 2 numbers, plus
the reference-free test of "plan-specific vs shared motion".

    python replan_verify.py <out json> <n_boot> <n_perm (unused)> <run dir: replan 8> <fork dir of that run>

Per chunk i, displacements from the chunk's start (metres): m = imagined, e = executed (after replanning), f = own plan
(fork), r = real-frame readout; all centred within (task, replan step) groups (singletons dropped).
  cov(a, b) = mean over rows and xyz of a * b (centred), reported in cm^2.
  Model: f = P + u, e = P + v (P = motion both futures share; u, v their own parts, independent), so
         p = cov(f, e), A = var(f) - p, B = var(e) - p.
  Gamma = cov(m, f - e) = k_u A - k_v B for m = g P + k_u u + k_v v + noise. Exactly 0 if the forecast holds only the
         shared motion (k_u = k_v = 0) whatever A and B are; > 0 if it carries more of its own plan's part than of
         what replanning did; < 0 if it anticipates the replans. No reference, no normalisation.
  kappa = Gamma / var(f - e): cm the forecast moves toward its own plan per cm the two futures differ.
Checks against the frozen code: alpha, beta by numpy lstsq; corr lines with np.corrcoef and an independent base.
"""
import json
import sys
from pathlib import Path

import numpy as np

import replan_placebo as P
import wam_interp.experiments.traj as T

PREDS = ("img", "sib", "real", "cmd", "fc")


def centre(x, key):
    out = np.empty_like(x)
    for g in np.unique(key):
        i = key == g
        out[i] = x[i] - x[i].mean(0)
    return out


def boot(fn, ep, task, nb):
    """Estimate and 95% percentile CI; episodes resampled within task."""
    rows = {e: np.flatnonzero(ep == e) for e in np.unique(ep)}
    pools = [np.unique(ep[task == q]) for q in np.unique(task)]
    rng, s = np.random.default_rng(7), []
    for _ in range(nb):
        s.append(fn(np.concatenate([rows[e] for p in pools for e in rng.choice(p, len(p))])))
    s = np.asarray(s)
    return {"est": float(fn(np.arange(len(ep)))), "ci95": np.quantile(s, [0.025, 0.975]).tolist(),
            "p_two_sided": float(min(1.0, 2 * min(np.mean(s <= 0), np.mean(s >= 0))))}


def main():
    out_path, nb, run, fork = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
    r = T.analyze(T.load_episodes(run), n_folds=5, lams_rel=P.S.LAMS)
    full = P.own_plan(r, fork)
    offs, s0 = [int(o) for o in r["offs"]], r["s_eef"]
    executed = int(np.min(np.diff(np.unique(r["t"]))))
    R = {"run": str(run), "by_h": []}
    for k, h in enumerate(offs):
        X = {"e": r["act"][:, k], "f": full[:, k]} | {p: r[p][:, k] for p in PREDS}
        ok = np.all([np.isfinite(v).all(1) for v in X.values()], axis=0)
        key = r["task"].astype(np.int64) * 1_000_000 + r["t"]
        ok &= np.isin(key, [g for g in np.unique(key[ok]) if (key[ok] == g).sum() > 1])
        key, task, ep, t, fold = key[ok], r["task"][ok], r["ep"][ok], r["t"][ok], r["fold"][ok]
        C = {n: centre(v[ok], key) for n, v in X.items()}
        cov = lambda a, b, i: float(1e4 * (a[i] * b[i]).sum(1).mean() / 3)  # noqa: E731  cm^2, per axis
        e, f = C["e"], C["f"]
        row = {"h": h, "n": int(ok.sum()), "p_cm2": cov(f, e, slice(None)),
               "A_cm2": cov(f, f, slice(None)) - cov(f, e, slice(None)),
               "B_cm2": cov(e, e, slice(None)) - cov(f, e, slice(None))}
        # independent corr lines (other-fold task x step mean of executed positions as the base)
        ab = X["e"][ok] + s0[ok]
        base = np.full_like(ab, np.nan)
        for i in range(len(ab)):
            same = (task == task[i]) & (t == t[i]) & (fold != fold[i])
            if same.any():
                base[i] = ab[same].mean(0)
        dep = {n: X[n][ok] + s0[ok] - base for n in ("e", "f", "img")}
        g = np.isfinite(base).all(1)
        row["corr_exec"] = float(np.corrcoef(dep["img"][g].ravel(), dep["e"][g].ravel())[0, 1])
        row["corr_full"] = float(np.corrcoef(dep["img"][g].ravel(), dep["f"][g].ravel())[0, 1])
        if h > executed:
            d = f - e
            Xr = np.stack([f.ravel(), e.ravel()], 1)
            for n in PREDS:
                m = C[n]
                ab_ = np.linalg.lstsq(Xr, m.ravel(), rcond=None)[0]
                row[n] = {"alpha_lstsq": float(ab_[0]), "beta_lstsq": float(ab_[1]),
                          "gamma_cm2": boot(lambda i: cov(m, d, i), ep, task, nb),
                          "kappa": boot(lambda i: cov(m, d, i) / cov(d, d, i), ep, task, nb),
                          "cov_with_f_cm2": cov(m, f, slice(None)), "cov_with_e_cm2": cov(m, e, slice(None))}
            row["shared_only_alpha_over_beta"] = row["B_cm2"] / row["A_cm2"]
        R["by_h"].append(row)
        print(json.dumps({k2: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a in
                                                                     ("alpha_lstsq", "beta_lstsq", "kappa")})
                          for k2, v in row.items()}), flush=True)
    out_path.write_text(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
