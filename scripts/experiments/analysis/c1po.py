"""C1PO (pre-registered 2026-11-26, written before any of these numbers were computed): does the imagined future carry
the executed path beyond what the present already says?

    python c1po.py <out json> <n_boot> <n_perm> <run dir> [<run dir> ...]          (replan_cpu.sbatch, 64 GB)

Runs: R1 / B / C / C2 (traj-16209, traj-b-16317, traj-c-16318, traj-c2-17317), LIBERO-Goal native closed loop.
C1 is corr(actual departure, imagined departure) at +32 steps, departure = ABSOLUTE position at +32 minus the
other-fold task x step mean of absolute position (traj.summarize's primary; displacement departures share the
current-position offset on both sides). Amended 2026-11-27 before any run: the first frozen version used displacement
departures by mistake. Its present-only baseline 'fc' z-scores latent dims (the flaw fixed in the probe) and
fits badly (10.5 cm vs 3.1 for the task mean), so C1 has never faced a fair present-only forecaster.

PRESENT-ONLY forecaster: centered ridge like the probe (traj.cross_fit, same episode folds, lambda grid x feature
count) from the current-frame real latent (unscaled) + EEF position + gripper width + task one-hot + step, each extra
block z-scored x 50 (as latent_events.py), fitted on the chunks' actual displacement at +32 (metres).

VALIDITY (per run): present-only error at +32 <= task-mean error (cm); else the baseline is unfit and no call is made.
GATE (per run): partial corr of the REAL future's readout with the actual departure given the present-only departure
      has lower 95% CI > 0.1 (a readout of the future can carry the path beyond the present); else unanswerable.
PRIMARY (per run): r_p = corr(resid(actual dep), resid(imagined dep)); each coordinate residualized by OLS on
      [1, present-only dep (3 coords)], 3 coords pooled; 95% CI from an episode bootstrap stratified by task.
      PRESENT if lower CI > 0.1 in >= 3 of the runs that pass validity and gate (at least 3 must);
      ABSENT if upper CI < 0.1 in >= 3; else INCONCLUSIVE.
SECONDARY (descriptive):
  - departure corr of img / present / nearest / real, and paired img - present;
  - partner null for r_p (imagination from another episode at the same task and step);
  - probe-free latent consistency (as 2605.07514, which has no present-only control): per chunk MSE of the imagined
    latent frames to the real ones vs (a) the current frame copied forward and (b) the present-only ridge prediction
    of those frames; paired differences overall and within quartiles of real latent change (their "background
    collapse": static futures are easy to predict).
"""
import json
import sys
from pathlib import Path

import numpy as np
from einops import rearrange, repeat

import goal_corr as G
import wam_interp.experiments.traj as T

H = 32
SESOI = 0.1
LAT_LAMS = [1e-2, 1e-1, 1.0]          # fewer lambdas for the latent-target ridge (memory: [M, K] per lambda)


def partial(a, b, z):
    """corr of a and b [M, 3] after OLS-residualizing each column on [1, z]; coords pooled."""
    return T._corr(T._resid(a, z), T._resid(b, z))


def present_features(eps, res):
    s = int(eps[0]["stride"])
    cur = np.stack([eps[i]["real"][t // s][:, 0].astype(np.float32).ravel() for i, t in zip(res["ep"], res["t"])])
    extra = [res["s_eef"], res["s_wid"][:, None], np.eye(int(res["task"].max()) + 1)[res["task"]],
             res["t"][:, None] / 100.0]
    z = [50.0 * (b - b.mean(0)) / np.where(b.std(0) > 0, b.std(0), 1.0) for b in extra]
    return np.concatenate([cur] + z, 1).astype(np.float32)


def latents(eps, res):
    """Real future, imagined and current latents per chunk, each [M, C, F, h, w] (F future latent frames; each
    latent frame packs 4 video frames, so F = 2 for the 32-step chunk)."""
    s = int(eps[0]["stride"])
    fut, img, cur = [], [], []
    for i, r_t in zip(res["ep"], res["t"]):
        e = eps[i]
        r = int(np.flatnonzero(e["t"] == r_t)[0])
        real = e["real"][int(r_t) // s].astype(np.float32)               # [C, F+1, h, w]
        fut.append(real[:, 1:])
        img.append(e["x0"][r].astype(np.float32))                        # [C, F, h, w]
        cur.append(repeat(real[:, 0], "c h w -> c f h w", f=real.shape[1] - 1))
    return np.stack(fut), np.stack(img), np.stack(cur)


def path_stats(res, pres, nb, n_perm):
    y, tm, ep, task, s0 = res["act"][:, -1], res["task_mean"][:, -1], res["ep"], res["task"], res["s_eef"]
    base = T.task_mean(y + s0, task, res["t"], res["fold"])            # absolute position, as traj.summarize
    d = {"act": y + s0 - base, "img": res["img"][:, -1] + s0 - base, "present": pres + s0 - base,
         "real": res["real"][:, -1] + s0 - base, "nearest": res["nearest"][:, -1] + s0 - base}
    reps = list(G.boot_rows(ep, task, nb))

    def stat(fn):
        return G.ci(float(fn(np.arange(len(ep)))), [fn(i) for i in reps])

    out = {"chunks": int(len(ep)), "episodes": int(len(np.unique(ep))),
           "error_cm": {k: float(np.nanmean(100 * np.linalg.norm(p - y, axis=1)))
                        for k, p in {"img": res["img"][:, -1], "present": pres, "task_mean": tm,
                                     "nearest": res["nearest"][:, -1], "real": res["real"][:, -1]}.items()},
           "partial": {k: stat(lambda i, k=k: partial(d["act"][i], d[k][i], d["present"][i])) for k in ("img", "real")},
           "dep_corr": {k: stat(lambda i, k=k: T._corr(d["act"][i], d[k][i])) for k in ("img", "present", "nearest", "real")},
           "img_minus_present": stat(lambda i: T._corr(d["act"][i], d["img"][i]) - T._corr(d["act"][i], d["present"][i]))}
    rng = np.random.default_rng(0)
    null = []
    for _ in range(n_perm):
        q = T.partners(task, res["t"], rng)
        k = q >= 0
        null.append(partial(d["act"][k], d["img"][q[k]], d["present"][k]))
    out["partial_null"] = [float(np.mean(null)), *np.quantile(null, [0.025, 0.975]).tolist()]
    out["valid"] = bool(out["error_cm"]["present"] <= out["error_cm"]["task_mean"])
    out["gate"] = bool(out["partial"]["real"]["ci95"][0] > SESOI)
    return out


def latent_stats(fut, img, cur, pres_lat, ep, task, nb):
    mse = {k: ((v - fut) ** 2).mean((1, 2, 3, 4)) for k, v in {"img": img, "copy": cur, "present": pres_lat}.items()}
    reps = list(G.boot_rows(ep, task, nb))
    out = {"mse": {k: float(v.mean()) for k, v in mse.items()}}
    for b in ("copy", "present"):
        diff = mse["img"] - mse[b]
        out[f"img_minus_{b}"] = G.ci(float(diff.mean()), [float(diff[i].mean()) for i in reps])
    q = np.quantile(mse["copy"], [0.25, 0.5, 0.75])                     # real latent change = copy MSE
    band = np.digitize(mse["copy"], q)
    out["img_minus_present_by_change_quartile"] = [float((mse["img"] - mse["present"])[band == b].mean()) for b in range(4)]
    out["img_minus_copy_by_change_quartile"] = [float((mse["img"] - mse["copy"])[band == b].mean()) for b in range(4)]
    return out


def call(runs):
    ok = {k: r for k, r in runs.items() if r["valid"] and r["gate"]}
    if len(ok) < 3:
        return f"no call: only {len(ok)} runs pass validity and gate"
    lo = [r["partial"]["img"]["ci95"][0] for r in ok.values()]
    hi = [r["partial"]["img"]["ci95"][1] for r in ok.values()]
    if sum(v > SESOI for v in lo) >= 3:
        return "PRESENT: the imagination carries the executed path beyond the present-only forecaster"
    if sum(v < SESOI for v in hi) >= 3:
        return "ABSENT: beyond the present-only forecaster the imagination adds < 0.1 partial corr"
    return "INCONCLUSIVE"


def selftest():
    rng = np.random.default_rng(0)
    m = 2000
    z = rng.normal(size=(m, 3))
    a = z + rng.normal(size=(m, 3))
    assert abs(partial(a, z + rng.normal(size=(m, 3)), z)) < 0.06            # shares only the present
    e = rng.normal(size=(m, 3))
    assert partial(z + e, z + e + 0.5 * rng.normal(size=(m, 3)), z) > 0.6   # shares beyond the present
    fut = rng.normal(size=(200, 2, 3, 2, 2)).astype(np.float32)
    ep, task = np.arange(200) // 4, (np.arange(200) // 4) % 3
    good = latent_stats(fut, fut + 0.1, fut + 1.0, fut + 0.5, ep, task, 100)
    assert good["img_minus_copy"]["ci95"][1] < 0 and good["img_minus_present"]["ci95"][1] < 0, good
    runs = {k: {"valid": True, "gate": True, "partial": {"img": {"ci95": [lo, lo + 0.2]}}} for k, lo in
            zip("abcd", (0.2, 0.15, 0.3, 0.05))}
    assert call(runs).startswith("PRESENT"), call(runs)
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, n_perm, runs = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), [Path(p) for p in sys.argv[4:]]
    R = {}
    for run in runs:
        eps = T.load_episodes(run)
        res = T.analyze(eps, n_folds=5, lams_rel=G.LAMS)
        x = present_features(eps, res)
        lams = [lam * x.shape[1] for lam in G.LAMS]
        _, pres, _ = T.cross_fit(x, res["act"][:, -1], res["fold"], {}, lams)
        R[run.name] = path_stats(res, pres, nb, n_perm)
        fut, img, cur = latents(eps, res)
        flat = rearrange(fut, "m c f h w -> m (c f h w)")
        _, pl, _ = T.cross_fit(x, flat, res["fold"], {}, [lam * x.shape[1] for lam in LAT_LAMS])
        R[run.name]["latent"] = latent_stats(fut, img, cur, pl.reshape(fut.shape).astype(np.float32),
                                             res["ep"], res["task"], nb)
        print(run.name, json.dumps({k: R[run.name][k] for k in ("valid", "gate", "error_cm", "partial")}), flush=True)
        out.write_text(json.dumps(R, indent=2))
    R["call"] = call({k: v for k, v in R.items()})
    print("CALL", R["call"], flush=True)
    out.write_text(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
