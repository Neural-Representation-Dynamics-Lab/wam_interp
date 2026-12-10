"""TAX0 (pre-registered 2026-11-25 before any labels were computed): stage 0 of the mentor's failure taxonomy (D17),
descriptive, on saved recordings. Does the imagined future show the INSTRUCTED task, and how does that cross with
episode success, ID (runs R1, B, C, C2: LIBERO-Goal, 400 episodes, 13 failures) vs OOD camera noise (run D, 100
episodes, 74 failures)?

    python tax0.py <out json> <n_boot> <unused> <run dir> [<run dir> ...]    (the run with cx0 is the OOD run)

Labeller: 10-way ridge (one-hot task) on the CHANGE of the future latents from the current-frame latent (future
latent frames minus frame 0), fitted on real future latents of ID successful episodes (5 folds by episode,
out-of-fold for training rows), applied unchanged to the imagined x0 (minus the same chunk's current-frame latent).
"Future correct" for a chunk = argmax is the instructed task. Decisive chunks: replans at t < 48 (before any
LIBERO-Goal success); an episode's future is correct if at least half of its decisive chunks are.
GATES (all must pass, else UNANSWERABLE with this labeller):
  G0a: out-of-fold real-future accuracy >= 0.8, and a current-frame-only classifier (same ridge) >= 0.2 lower.
  G0b (known answer, run B): the imagination under the next task's instruction on the same observation (don) is
       classified as task k+1 in >= 0.7 of decisive chunks, and the native x0 as task k in >= 0.7.
DESCRIPTIVE (no primary claim at stage 0): per condition the 2 x 2 counts (future correct / incorrect x success /
failure), P(future correct | failure) with a Clopper-Pearson 95% interval, P(success | correct) - P(success |
incorrect) with a bootstrap over episodes within task. OOD: also with the clean-image counterfactual imagination
(cx0) and the labeller's accuracy on OOD real futures (are the OOD states readable at all?).
"""
import json
import sys
from pathlib import Path

import numpy as np
from einops import rearrange

import wam_interp.experiments.traj as T

LAMS, T_DECISIVE = [1e-3, 1e-2, 1e-1, 1.0, 10.0], 48


def success_of(run, e):
    (res,) = list(Path(run, "closed_loop", e["task"]).glob("*/libero_*.json"))
    return bool(json.loads(res.read_text())["tasks"][0]["trials"][int(e["id"].rsplit("ep", 1)[1])]["success"])


def chg(fut, cur):
    return rearrange(fut.astype(np.float32) - cur.astype(np.float32)[:, None], "c f h w -> (c f h w)")


def rows_of(run, eps, tasks, ood):
    out = []
    for i, e in enumerate(eps):
        s, ok = int(e["stride"]), success_of(run, e)
        for r, t in enumerate(e["t"]):
            t = int(t)
            if t >= T_DECISIVE or t // s >= len(e["real"]):
                continue
            real = e["real"][t // s]
            cur = real[:, 0]
            row = {"run": run.name, "ep": f"{run.name}/{e['id']}", "task": tasks.index(e["task"]), "t": t,
                   "success": ok, "ood": ood, "real": chg(real[:, 1:], cur), "img": chg(e["x0"][r], cur),
                   "cur": rearrange(cur.astype(np.float32), "c h w -> (c h w)")}
            if "don" in e:
                row["don"] = chg(e["don"][r], cur)
            if "cx0" in e:
                row["cln"] = chg(e["cx0"][r], cur)
            out.append(row)
    return out


def classify(rows, n_tasks):
    """Out-of-fold scores on training rows (ID successes), fold-matched scores for everything else."""
    train = [r for r in rows if not r["ood"] and r["success"]]
    eps = sorted({r["ep"] for r in rows})
    fold_of = {e: k % 5 for k, e in enumerate(eps)}
    fold = np.array([fold_of[r["ep"]] for r in train])
    y = np.eye(n_tasks)[[r["task"] for r in train]]
    q = {}
    for name in ("real", "img", "don", "cln"):
        idx = [i for i, r in enumerate(rows) if name in r]
        if idx:
            q[name] = (np.stack([rows[i][name] for i in idx]), np.array([fold_of[rows[i]["ep"]] for i in idx]), idx)
    lams = [lam * train[0]["real"].size for lam in LAMS]
    _, oof, out = T.cross_fit(np.stack([r["real"] for r in train]), y, fold, {k: v[:2] for k, v in q.items()}, lams)
    _, oof_cur, _ = T.cross_fit(np.stack([r["cur"] for r in train]), y, fold, {},
                                [lam * train[0]["cur"].size for lam in LAMS])
    pred = {k: {i: int(np.argmax(out[k][j])) for j, i in enumerate(v[2])} for k, v in q.items()}
    train_acc = float(np.mean(np.argmax(oof, 1) == np.argmax(y, 1)))
    cur_acc = float(np.mean(np.argmax(oof_cur, 1) == np.argmax(y, 1)))
    return pred, train_acc, cur_acc


def clopper(k, n):
    from math import comb

    def cdf(x, p):
        return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(x + 1))

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: 1 - cdf(k - 1, p) < 0.025)
    high = 1.0 if k == n else solve(lambda p: cdf(k, p) > 0.025)
    return [low, high]


def table(eps_lab, nb, rng):
    """eps_lab: list of (task, future_correct, success) per episode."""
    a = np.array(eps_lab, dtype=float)
    cells = {f"F{int(f)}_S{int(s)}": int(((a[:, 1] == f) & (a[:, 2] == s)).sum()) for f in (1, 0) for s in (1, 0)}
    fail = a[a[:, 2] == 0]
    res = {"episodes": len(a), "cells": cells,
           "p_future_correct_given_failure": (float(fail[:, 1].mean()) if len(fail) else None,
                                              clopper(int(fail[:, 1].sum()), len(fail)) if len(fail) else None)}

    def rd(x):
        c, w = x[x[:, 1] == 1], x[x[:, 1] == 0]
        return float(c[:, 2].mean() - w[:, 2].mean()) if len(c) and len(w) else np.nan
    strata = [np.flatnonzero(a[:, 0] == k) for k in np.unique(a[:, 0])]
    reps = [rd(a[np.concatenate([rng.choice(s, len(s)) for s in strata])]) for _ in range(nb)]
    reps = [x for x in reps if np.isfinite(x)]
    res["risk_difference"] = {"est": rd(a), "ci95": np.quantile(reps, [0.025, 0.975]).tolist() if reps else None,
                              "valid_reps": len(reps)}
    return res


def episode_labels(rows, pred, name):
    by = {}
    for i, r in enumerate(rows):
        if i in pred.get(name, {}):
            by.setdefault(r["ep"], []).append((r["task"], pred[name][i] == r["task"], r["success"]))
    return [(v[0][0], float(np.mean([c for _, c, _ in v]) >= 0.5), float(v[0][2])) for v in by.values()]


def main():
    out, nb, runs = Path(sys.argv[1]), int(sys.argv[2]), [Path(p) for p in sys.argv[4:]]
    data = {run: T.load_episodes(run) for run in runs}
    tasks = sorted({e["task"] for eps in data.values() for e in eps})
    rows = [r for run, eps in data.items() for r in rows_of(run, eps, tasks, any("cx0" in e for e in eps))]
    pred, train_acc, cur_acc = classify(rows, len(tasks))
    don = [(i, r) for i, r in enumerate(rows) if "don" in r]
    don_acc = float(np.mean([pred["don"][i] == (r["task"] + 1) % len(tasks) for i, r in don])) if don else None
    b_runs = {r["run"] for _, r in don}
    x0_acc_b = float(np.mean([pred["img"][i] == r["task"] for i, r in enumerate(rows) if r["run"] in b_runs]))
    gates = {"G0a_real_acc": train_acc, "G0a_current_acc": cur_acc, "G0b_don_as_next_task": don_acc,
             "G0b_x0_as_task_in_B": x0_acc_b,
             "passed": bool(train_acc >= 0.8 and cur_acc <= train_acc - 0.2 and don_acc is not None and
                            don_acc >= 0.7 and x0_acc_b >= 0.7)}
    rng = np.random.default_rng(0)
    R = {"tasks": tasks, "decisive_t_lt": T_DECISIVE, "chunks": len(rows), "gates": gates}
    if gates["passed"]:
        for cond, sel in (("ID", lambda r: not r["ood"]), ("OOD_camera_noise", lambda r: r["ood"])):
            sub = [i for i, r in enumerate(rows) if sel(r)]
            sub_rows = [rows[i] for i in sub]
            sub_pred = {k: {j: v[i] for j, i in enumerate(sub) if i in v} for k, v in pred.items()}
            R[cond] = {"x0": table(episode_labels(sub_rows, sub_pred, "img"), nb, rng),
                       "real_future_acc": float(np.mean([sub_pred["real"][j] == r["task"]
                                                         for j, r in enumerate(sub_rows)]))}
            if cond.startswith("OOD"):
                R[cond]["clean_counterfactual_cx0"] = table(episode_labels(sub_rows, sub_pred, "cln"), nb, rng)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
