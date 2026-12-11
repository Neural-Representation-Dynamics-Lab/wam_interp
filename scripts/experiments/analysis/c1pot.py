"""C1PO-T (pre-registered 2026-11-26, before these statistics were computed): trajectory correspondence made
systematic across replan intervals (mentor 11-24: "more systematic across replanning intervals"; Roadmap E6: per-replan
and horizon-binned alignment, constant-velocity baseline).

    python c1pot.py <out json> <n_boot> <unused> <T1 run dir> [...]      (compact T1 runs: readouts.npz, k from name)

Runs: T1, LIBERO-Goal 10 tasks x inits 0-9, the same 100 starts at replan k = 4 / 8 / 16 / 24 / 32 (t1-k4-17436,
t1-k8-17437, t1-k16-tail-17572, t1-k24-17439, t1-k32-17429). Each run's probe was fitted on its own real latents
(T1's failed cross-run check), so every statistic here is computed within a run and only then compared across k.
Per run and horizon h (4..32 steps): departure = ABSOLUTE position minus the other-fold task x step mean (as C1;
amended 2026-11-27 before any run from displacement departures); partial corr of
imagined with actual departure given a PRESENT-STATE ridge forecaster (EEF position, gripper width, task one-hot,
step; the compact runs keep no current-frame latents, so this is weaker than C1PO's present-only forecaster);
cm error of img / present / nearest state / task mean / constant velocity.
PRIMARY: d = partial(k = 32, h = 32) - partial(k = 4, h = 32); 95% bootstrap over the shared episodes (task, init),
stratified by task, resampled jointly across runs. "No anticipation" (C2) predicts RISES: a forecast executed for
longer before the next replan matches the executed path better. RISES if lower > 0.1; FLAT if the CI lies within
[-0.1, 0.1]; FALLS if upper < -0.1; else INCONCLUSIVE.
DESCRIPTIVE: the full k x h table of partial corr, departure corr and cm errors; per k, partial at h <= k vs h > k.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

import goal_corr as G
import wam_interp.experiments.traj as T

spec = importlib.util.spec_from_file_location("c1po", Path(__file__).with_name("c1po.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def load(run):
    with np.load(Path(run) / "readouts.npz") as z:
        R = {k: z[k] for k in ("ep", "fold", "t", "act", "img", "task_mean", "nearest", "velocity", "s_eef", "s_wid",
                               "task", "offs", "episodes")}
    R["id"] = R["episodes"][R["ep"]]                                     # episode id per chunk, shared across runs
    R["base"] = absolute_base(R)
    return R


def absolute_base(R):
    """[M, H, 3] other-fold task x step mean of the ABSOLUTE position at every horizon (C1's departure baseline)."""
    return np.stack([T.task_mean(R["act"][:, j] + R["s_eef"], R["task"], R["t"], R["fold"])
                     for j in range(R["act"].shape[1])], 1)


def present_state(R):
    """[M, n-1, 3] present-state ridge forecast of the displacement at every horizon, cross-fitted by episode fold."""
    onehot = np.eye(int(R["task"].max()) + 1)[R["task"]]
    x = np.concatenate([R["s_eef"], R["s_wid"][:, None], onehot, R["t"][:, None] / 100.0], 1)
    x = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1.0)
    m, h = R["act"].shape[:2]
    _, fit, _ = T.cross_fit(x, R["act"].reshape(m, h * 3), R["fold"], {}, [1e-2, 1e-1, 1.0, 10.0, 100.0])
    return fit.reshape(m, h, 3)


def stats_at(R, pres, rows, j):
    off = R["s_eef"][rows] - R["base"][rows, j]                          # absolute positions minus their task x step mean
    a, i, p = R["act"][rows, j] + off, R["img"][rows, j] + off, pres[rows, j] + off
    return P.partial(a, i, p), T._corr(a, i)


def table(R, pres):
    rows = np.arange(len(R["ep"]))
    out = {}
    for j, h in enumerate(R["offs"]):
        part, dep = stats_at(R, pres, rows, j)
        err = {k: float(np.nanmean(100 * np.linalg.norm(v[:, j] - R["act"][:, j], axis=1)))
               for k, v in (("img", R["img"]), ("present", pres), ("nearest", R["nearest"]), ("task_mean", R["task_mean"]),
                            ("velocity", R["velocity"]))}
        out[str(int(h))] = {"partial_img": part, "dep_corr_img": dep, "error_cm": err}
    return out


def primary(runs, pres, nb):
    ids = sorted(set.intersection(*[set(R["id"].tolist()) for R in runs.values()]))
    task_of = {e: e.split("/")[0] for e in ids}
    strata = [[e for e in ids if task_of[e] == t] for t in sorted(set(task_of.values()))]
    rows = {k: {e: np.flatnonzero(R["id"] == e) for e in ids} for k, R in runs.items()}

    def d(sample):
        val = {}
        for k in (4, 32):
            r = np.concatenate([rows[k][e] for e in sample])
            val[k] = stats_at(runs[k], pres[k], r, len(runs[k]["offs"]) - 1)[0]
        return val[32] - val[4]

    rng = np.random.default_rng(0)
    bs = [d([st[i] for st in strata for i in rng.integers(0, len(st), len(st))]) for _ in range(nb)]
    lo, hi = np.percentile(bs, [2.5, 97.5]).tolist()
    est = d(ids)
    call = ("RISES" if lo > 0.1 else "FALLS" if hi < -0.1 else "FLAT" if lo >= -0.1 and hi <= 0.1 else "INCONCLUSIVE")
    return {"est": est, "ci95": [lo, hi], "episodes": len(ids), "call": call}


def selftest():
    rng = np.random.default_rng(5)
    runs, pres = {}, {}
    for k, noise in ((4, 2.0), (32, 0.3)):                 # planted: the k = 32 forecast tracks the departure better
        m, ids = 600, np.array([f"t{i % 6}/ep{i // 6:03d}" for i in range(100)])
        ep = np.repeat(np.arange(100), 6)
        s = rng.normal(size=(m, 3)) * 0.05
        dep = rng.normal(size=(m, 8, 3)) * 0.02
        act = dep + s[:, None]
        R = {"ep": ep, "fold": ep % 5, "t": np.tile(np.arange(6) * 8, 100), "act": act,
             "img": act + noise * 0.02 * rng.normal(size=act.shape), "task_mean": np.zeros_like(act),
             "nearest": np.zeros_like(act), "velocity": np.zeros_like(act), "s_eef": s, "s_wid": np.zeros(m),
             "task": ep % 6, "offs": 4 * np.arange(1, 9), "episodes": ids}
        R["id"] = ids[ep]
        R["base"] = absolute_base(R)
        runs[k], pres[k] = R, np.repeat(s[:, None], 8, 1)
    r = primary(runs, pres, 200)
    assert r["call"] == "RISES", r
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, paths = Path(sys.argv[1]), int(sys.argv[2]), [Path(p) for p in sys.argv[4:]]
    runs = {int(re.search(r"t1-k(\d+)", p.name).group(1)): load(p) for p in paths}
    pres = {k: present_state(R) for k, R in runs.items()}
    res = {"tables": {f"k{k}": table(runs[k], pres[k]) for k in sorted(runs)},
           "primary": primary(runs, pres, nb) if {4, 32} <= set(runs) else "missing k = 4 or 32"}
    res["within_vs_beyond_k"] = {}
    for k in sorted(runs):
        offs = runs[k]["offs"]
        tab = res["tables"][f"k{k}"]
        res["within_vs_beyond_k"][f"k{k}"] = {
            "h<=k": float(np.mean([tab[str(int(h))]["partial_img"] for h in offs if h <= k])),
            "h>k": float(np.mean([tab[str(int(h))]["partial_img"] for h in offs if h > k])) if any(offs > k) else None}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
