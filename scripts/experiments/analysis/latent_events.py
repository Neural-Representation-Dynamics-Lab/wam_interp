"""G1b and S1 (queue, pre-stated 2026-11-25 before running): does the imagined future carry WHEN the robot grasps, and
WHETHER the episode will succeed, beyond what the current frame already says?

    python latent_events.py <out json> <n_boot> <unused> <task: grasp|success> <run dir> [<run dir> ...]

For each forecast (chunk at step t) a ridge score is cross-fitted (5 folds by episode) on REAL latents and applied
unchanged to IMAGINED latents of the same chunks:
  real     real future latent frames 1..h/4 (the outcome as filmed; reference)
  img      imagined future latent frames 1..h/4, scored by the real-trained model
  current  current-frame latent + task one-hot + step (what is known without any future)
Labels: grasp = the executed gripper command closes within (t, t + 32]; success = the episode succeeds.
GATE (power check): AUC(real) - AUC(current) 95% CI > 0, else the question is unanswerable with these latents.
PRIMARY (only read if the gate passes): AUC(img) - AUC(current) 95% CI > 0 -> the imagination carries the event or
outcome beyond the current frame; < 0 -> worse; else inconclusive. Paired bootstrap over episodes within task.
"""
import json
import sys
from pathlib import Path

import numpy as np
from einops import rearrange

import goal_corr as G
import wam_interp.experiments.traj as T

LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
H = 32


def features(eps):
    tasks = sorted({e["task"] for e in eps})
    rows = []
    for i, e in enumerate(eps):
        s = int(e["stride"])
        g = G.executed_gripper(e)
        close, _ = G.events(g)
        success = bool(e["success"]) if "success" in e else None
        for r, t in enumerate(e["t"]):
            t = int(t)
            if t // s >= len(e["real"]):
                continue
            real = e["real"][t // s].astype(np.float32)                    # [C, F+1, h, w]
            img = e["x0"][r].astype(np.float32)                            # [C, F, h, w]
            n = H // s
            rows.append({"ep": i, "task": tasks.index(e["task"]), "t": t,
                         "real": rearrange(real[:, 1:n + 1], "c f h w -> (c f h w)"),
                         "img": rearrange(img[:, :n], "c f h w -> (c f h w)"),
                         "cur": rearrange(real[:, 0], "c h w -> (c h w)"),
                         "grasp": bool(((close > t) & (close <= t + H)).any()), "success": success})
    return rows, len(tasks)


def cross_scores(rows, n_tasks, label):
    y = np.array([float(r[label]) for r in rows])[:, None]
    ep = np.array([r["ep"] for r in rows])
    fold = ep % 5
    real, img = np.stack([r["real"] for r in rows]), np.stack([r["img"] for r in rows])
    onehot = np.eye(n_tasks)[[r["task"] for r in rows]]
    step = np.array([[r["t"] / 100.0] for r in rows])
    cur = np.concatenate([np.stack([r["cur"] for r in rows]), 50.0 * onehot, 50.0 * step], 1)
    lams = [lam * real.shape[1] for lam in LAMS]
    _, s_real, q = T.cross_fit(real, y, fold, {"img": (img, fold)}, lams)
    _, s_cur, _ = T.cross_fit(cur, y, fold, {}, [lam * cur.shape[1] for lam in LAMS])
    return {"real": s_real[:, 0], "img": q["img"][:, 0], "current": s_cur[:, 0]}, y[:, 0].astype(bool), ep


def evaluate(scores, y, ep, task, nb):
    est = {k: G.auc(v, y) for k, v in scores.items()}
    reps = {k: [] for k in ("real-current", "img-current", "img-real")}
    for i in G.boot_rows(ep, task, nb):
        a = {k: G.auc(v[i], y[i]) for k, v in scores.items()}
        reps["real-current"].append(a["real"] - a["current"])
        reps["img-current"].append(a["img"] - a["current"])
        reps["img-real"].append(a["img"] - a["real"])
    d = {k: G.ci(est[k.split("-")[0]] - est[k.split("-")[1]], v) for k, v in reps.items()}
    gate = d["real-current"]["ci95"][0] > 0
    lo, hi = d["img-current"]["ci95"]
    call = ("unanswerable (gate failed)" if not gate else "carries it beyond the current frame" if lo > 0
            else "worse than the current frame" if hi < 0 else "inconclusive")
    return {"auc": est, "diff": d, "gate_passed": bool(gate), "call": call, "n": int(len(y)), "positives": int(y.sum())}


def selftest():
    rng = np.random.default_rng(0)
    n, d = 400, 60
    y = rng.random(n) < 0.4
    z = rng.normal(size=(n, d))
    real = z + 1.5 * y[:, None] * np.r_[np.ones(5), np.zeros(d - 5)]
    rows = [{"ep": i // 4, "task": (i // 4) % 3, "t": 8 * (i % 4), "real": real[i], "cur": rng.normal(size=d),
             "img": real[i] + 0.5 * rng.normal(size=d), "grasp": bool(y[i]), "success": None} for i in range(n)]
    sc, yy, ep = cross_scores(rows, 3, "grasp")
    r = evaluate(sc, yy, ep, np.array([row["task"] for row in rows]), 200)
    assert r["gate_passed"] and r["call"] == "carries it beyond the current frame", r
    for row in rows:
        row["img"] = rng.normal(size=d)                                   # imagination without the event
    sc, yy, ep = cross_scores(rows, 3, "grasp")
    r2 = evaluate(sc, yy, ep, np.array([row["task"] for row in rows]), 200)
    assert r2["call"] in ("inconclusive", "worse than the current frame"), r2
    print("selftest ok", r["auc"], r2["auc"], flush=True)


def main():
    selftest()
    # replan_cpu.sbatch prefixes every argument after <n_perm> with the results dir, so keep only the label's name
    out, nb, label, runs = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]).name, [Path(p) for p in sys.argv[5:]]
    R = {}
    for run in runs:
        eps = T.load_episodes(run)
        if label.startswith("success"):            # episode k <-> trials[k] of its task's result (as in replan_fork.py)
            for e in eps:
                (res,) = list(Path(run, "closed_loop", e["task"]).glob("*/libero_*.json"))
                trials = json.loads(res.read_text())["tasks"][0]["trials"]
                e["success"] = bool(trials[int(e["id"].rsplit("ep", 1)[1])]["success"])
        rows, n_tasks = features(eps)
        if label == "success_early":               # S1b: forecasts from the first 40 steps only, no step feature
            rows = [r | {"t": 0} for r in rows if r["t"] <= 40]   # (the step index leaked the outcome in S1)
        sc, y, ep = cross_scores(rows, n_tasks, "success" if label == "success_early" else label)
        R[run.name] = evaluate(sc, y, ep, np.array([r["task"] for r in rows]), nb)
        print(run.name, label, json.dumps({k: R[run.name][k] for k in ("auc", "gate_passed", "call", "n", "positives")}),
              flush=True)
        out.write_text(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
