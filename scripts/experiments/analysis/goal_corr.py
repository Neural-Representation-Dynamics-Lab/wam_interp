"""Goal correspondence (queue G1, G2; pre-stated 2026-11-25 before running): does the imagined future predict WHEN the
executed robot grasps or releases, and WHERE it is at that moment?

    python goal_corr.py <out json> <n_boot> <unused> <run dir> [<run dir> ...]

Executed gripper events come from the executed commands (each replan's decoded chunk, only the steps actually run):
a close event at step s when the gripper command turns from open (<= 0) to closed (> 0); open events the reverse.
For each forecast at step t and window h in {8, 16, 24, 32}: y = 1 if a close (open) event happens in (t, t + h].
Scores (higher = more closing by +h), from each source's gripper-width change at +h, sign set so that the measured
executed width gives AUC > 0.5:
  img   imagined video readout          real  readout of the real future frames (reference, sees the outcome)
  task  task-typical width change at this step (other folds)    near  nearest similar state's width change
  plan  the forecast's own commanded gripper: 1 if its 32-step chunk closes within h steps, else 0
G1 primary: AUC(img) - AUC(task) for close events at h = 32, paired bootstrap over episodes within task; 95% CI > 0
  -> the imagination carries episode-specific grasp timing beyond the task schedule; < 0 -> worse; else inconclusive.
G2 (where): forecasts with a close event at tau in (t, t + 32]: position at tau (linear interpolation on the 4-step
  grid) from img / real / task / near vs the executed EEF at tau: mean error in cm, and the correlation of departures
  from the task-typical contact position. Descriptive.
Raw units only (AUC, cm, correlation); nothing is divided by a reference.
"""
import json
import sys
from pathlib import Path

import numpy as np

import wam_interp.experiments.traj as T

LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
WINDOWS = (8, 16, 24, 32)
SOURCES = ("img", "real", "task", "near", "plan")


def auc(score, y):
    """Mann-Whitney AUC with average ranks for ties; nan if one class is empty."""
    y = y.astype(bool)
    if y.all() or not y.any():
        return float("nan")
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    n1 = y.sum()
    return float((rank[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (~y).sum()))


def executed_gripper(e):
    """Executed gripper command per policy step [T] from the replans' chunks (only the steps each ran)."""
    n, ts = len(e["eef"]) - 1, [int(x) for x in e["t"]]
    g = np.full(n, np.nan)
    for r, t in enumerate(ts):
        end = ts[r + 1] if r + 1 < len(ts) else n
        k = min(end - t, len(e["cmd"][r]))
        g[t:t + k] = e["cmd"][r][:k, 6]
    return g


def events(g):
    """Close / open event steps from a command series (state before step 0 = open)."""
    closed = g > 0
    prev = np.concatenate([[False], closed[:-1]])
    return np.flatnonzero(closed & ~prev), np.flatnonzero(~closed & prev)


def boot_rows(ep, task, nb, seed=0):
    rows = {e: np.flatnonzero(ep == e) for e in np.unique(ep)}
    pools = [np.unique(ep[task == q]) for q in np.unique(task)]
    rng = np.random.default_rng(seed)
    for _ in range(nb):
        yield np.concatenate([rows[e] for p in pools for e in rng.choice(p, len(p))])


def ci(est, reps):
    reps = np.asarray(reps)
    reps = reps[np.isfinite(reps)]
    return {"est": est, "ci95": np.quantile(reps, [0.025, 0.975]).tolist() if len(reps) else [np.nan, np.nan],
            "p_two_sided": float(min(1.0, 2 * min(np.mean(reps <= 0), np.mean(reps >= 0)))) if len(reps) else np.nan}


def nearest_wid(r):
    state = np.concatenate([r["s_eef"], r["s_wid"][:, None]], 1)
    out = np.full(r["act_wid"].shape, np.nan)
    for i in range(len(state)):
        same = np.flatnonzero((r["task"] == r["task"][i]) & (r["t"] == r["t"][i]) & (r["fold"] != r["fold"][i]))
        if len(same):
            out[i] = r["act_wid"][same[np.argmin(np.linalg.norm(state[same] - state[i], axis=1))]]
    return out


def analyze_run(run, nb):
    eps = T.load_episodes(run)
    r = T.analyze(eps, n_folds=5, lams_rel=LAMS)
    offs, M = [int(o) for o in r["offs"]], len(r["t"])
    G = [executed_gripper(e) for e in eps]
    EV = [events(g) for g in G]
    wid = {"img": r["img_wid"], "real": r["real_wid"], "exec": r["act_wid"],
           "task": T.task_mean(r["act_wid"], r["task"], r["t"], r["fold"]), "near": nearest_wid(r)}
    # sign: closing must lower the score of the measured executed width for AUC > 0.5
    k32 = offs.index(32)
    y32 = np.array([((EV[e][0] > t) & (EV[e][0] <= t + 32)).any() for e, t in zip(r["ep"], r["t"])])
    sign = 1.0 if auc(-wid["exec"][:, k32], y32) >= 0.5 else -1.0
    R = {"run": str(run), "chunks": M, "episodes": len(eps), "width_sign": sign,
         "exec_auc_close32": auc(-sign * wid["exec"][:, k32], y32), "windows": {}}
    for h in WINDOWS:
        k = offs.index(h)
        for kind, idx in (("close", 0), ("open", 1)):
            y = np.array([((EV[e][idx] > t) & (EV[e][idx] <= t + h)).any() for e, t in zip(r["ep"], r["t"])])
            s = -sign if kind == "close" else sign
            sc = {n: s * wid[n][:, k] for n in ("img", "real", "task", "near")}
            plan = []
            for e, t in zip(r["ep"], r["t"]):
                (ri,) = np.flatnonzero(np.asarray(eps[e]["t"]) == t)
                g = eps[e]["cmd"][ri][:h, 6]
                c, o = events(np.concatenate([[G[e][t - 1] if t > 0 else -1.0], g]))   # index 0 = state before t
                plan.append(float((c >= 1).any()) if kind == "close" else float((o >= 1).any()))
            sc["plan"] = np.array(plan)
            ok = np.all([np.isfinite(v) for v in sc.values()], axis=0)
            est = {n: auc(v[ok], y[ok]) for n, v in sc.items()}
            reps = {n: [] for n in SOURCES} | {"img_minus_task": [], "img_minus_near": [], "img_minus_real": []}
            for i in boot_rows(r["ep"][ok], r["task"][ok], nb):
                a = {n: auc(v[ok][i], y[ok][i]) for n, v in sc.items()}
                for n in SOURCES:
                    reps[n].append(a[n])
                for b in ("task", "near", "real"):
                    reps[f"img_minus_{b}"].append(a["img"] - a[b])
            R["windows"][f"{kind}{h}"] = {"n": int(ok.sum()), "positives": int(y[ok].sum()),
                                         **{n: ci(est[n], reps[n]) for n in SOURCES},
                                         **{f"img_minus_{b}": ci(est["img"] - est[b], reps[f"img_minus_{b}"])
                                            for b in ("task", "near", "real")}}
    # G2: position at the executed close moment
    pos = {"img": r["img"], "real": r["real"], "task": T.task_mean(r["act"], r["task"], r["t"], r["fold"]),
           "near": r["nearest"]}
    grid = np.array([0] + offs)
    rows, target, est_pos = [], [], {n: [] for n in pos}
    for i, (e, t) in enumerate(zip(r["ep"], r["t"])):
        c = EV[e][0]
        c = c[(c > t) & (c <= t + 32)]
        if not len(c):
            continue
        tau = int(c[0])
        rows.append(i)
        target.append(eps[e]["eef"][tau] - r["s_eef"][i])
        for n, p in pos.items():
            traj = np.concatenate([np.zeros((1, 3)), p[i]], 0)
            est_pos[n].append(np.array([np.interp(tau - t, grid, traj[:, d]) for d in range(3)]))
    rows, target = np.array(rows), np.array(target)
    est_pos = {n: np.array(v) for n, v in est_pos.items()}
    G2 = {"n": int(len(rows))}
    if len(rows):
        ep, task = r["ep"][rows], r["task"][rows]
        base = est_pos["task"]
        for n in ("img", "real", "task", "near"):
            err = 100 * np.linalg.norm(est_pos[n] - target, axis=1)
            fe = lambda i, err=err: float(np.nanmean(err[i]))  # noqa: E731
            G2[f"{n}_err_cm"] = ci(fe(np.arange(len(rows))), [fe(i) for i in boot_rows(ep, task, nb)])
            if n != "task":
                dep, dt = est_pos[n] - base, target - base
                ok = np.isfinite(dep).all(1) & np.isfinite(dt).all(1)
                fc = lambda i, dep=dep, dt=dt, ok=ok: float(np.corrcoef(dep[i][ok[i]].ravel(), dt[i][ok[i]].ravel())[0, 1])  # noqa: E731
                G2[f"{n}_departure_corr"] = ci(fc(np.arange(len(rows))), [fc(i) for i in boot_rows(ep, task, nb)])
    R["G2_contact_position"] = G2
    pr = R["windows"]["close32"]["img_minus_task"]
    lo, hi = pr["ci95"]
    R["G1_call"] = "beyond task schedule" if lo > 0 else "worse than task schedule" if hi < 0 else "inconclusive"
    return R


def selftest():
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.3
    assert abs(auc(y + rng.normal(0, 0.1, 400), y) - 1.0) < 0.02
    assert abs(auc(rng.normal(size=400), y) - 0.5) < 0.08
    assert abs(auc(np.zeros(400), y) - 0.5) < 1e-9                       # all ties -> 0.5
    c, o = events(np.array([-1, -1, 1, 1, -1, 1]))
    assert list(c) == [2, 5] and list(o) == [4], (c, o)
    e = {"eef": np.zeros((13, 3)), "t": np.array([0, 4, 8]),
         "cmd": np.stack([np.full((32, 7), v) for v in (-1.0, 1.0, -1.0)])}
    g = executed_gripper(e)
    assert list(g) == [-1] * 4 + [1] * 4 + [-1] * 4, g
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, runs = Path(sys.argv[1]), int(sys.argv[2]), [Path(p) for p in sys.argv[4:]]
    R = {}
    for run in runs:
        R[run.name] = analyze_run(run, nb)
        w = R[run.name]["windows"]["close32"]
        print(run.name, "sign", R[run.name]["width_sign"], "exec AUC", round(R[run.name]["exec_auc_close32"], 3),
              "close32 n", w["n"], "pos", w["positives"], {n: round(w[n]["est"], 3) for n in SOURCES},
              "img-task", np.round(w["img_minus_task"]["ci95"], 3), R[run.name]["G1_call"], flush=True)
        out.write_text(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
