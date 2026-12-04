"""Replan-frequency study, stage 1 (exploratory, saved data only).

    python replan_stage1.py <out json> <n_boot> <n_perm> <run A dir: replan 32> <run B dir: replan 8> [extra run dir ...]

Runs A and B share tasks, init states and per-call seeds; only the replan interval differs. Extra runs (e.g. replan 32
on other inits, camera noise) enter only the per-replan offset section.
* recompute: absolute-departure corr at +32 (imagined, real-frame readout) per run with the current traj.py.
* t0: the first chunk of every episode has the same observation and seed in both runs, so the imagination is the
  same and only the execution differs. delta0 = corr(img0, act_B) - corr(img0, act_A) at +32 (paired).
* matched: gap (imagined - real) of B on chunks at t % 32 == 0 vs A, paired by episode.
* horizon: imagined, real and gap at every offset (+4 ... +32) per run.
* extras: departure variance, imagined vs sibling seed, imagined vs own plan (cosine), groups with >= 4 other-fold
  episodes, and the score difference with numerator and denominator bootstrapped together.
"""
import json
import sys
from pathlib import Path

import numpy as np

import wam_interp.experiments.traj as T

LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
out_path, NB, NP = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
roots = {"A": Path(sys.argv[4]), "B": Path(sys.argv[5])} | {f"extra:{Path(a).name}": Path(a) for a in sys.argv[6:]}
eps = {k: T.load_episodes(r) for k, r in roots.items()}
res_all = {k: T.analyze(e, n_folds=5, lams_rel=LAMS) for k, e in eps.items()}
res = {k: res_all[k] for k in ("A", "B")}
R = {"runs": {k: str(r) for k, r in roots.items()}}


def deps(r, k):
    """Absolute departures from the task x step mean at offset index k: actual, imagined, real-frame [M, 3] each,
    and the base [M, 3]."""
    s0 = r["s_eef"]
    a = r["act"][:, k] + s0
    base = T.task_mean(a, r["task"], r["t"], r["fold"])
    return a - base, r["img"][:, k] + s0 - base, r["real"][:, k] + s0 - base, base


def ids(r):
    return np.array([r["episodes"][e] for e in r["ep"]])


def paired_boot(fn, ia, ib):
    """fn(rows A, rows B) -> float; estimate and 95% CI resampling episodes present in both runs."""
    keys = sorted(set(ia) & set(ib))
    ga, gb = [np.flatnonzero(ia == q) for q in keys], [np.flatnonzero(ib == q) for q in keys]
    rng = np.random.default_rng(0)
    stats = []
    for _ in range(NB):
        pick = rng.integers(0, len(keys), len(keys))
        stats.append(fn(np.concatenate([ga[j] for j in pick]), np.concatenate([gb[j] for j in pick])))
    lo, hi = np.nanquantile(stats, [0.025, 0.975])
    return float(fn(np.concatenate(ga), np.concatenate(gb))), float(lo), float(hi)


def null_img(r, k, da):
    """Partner null for the imagined departure at offset k (same task and step, another episode)."""
    s0, out, rng = r["s_eef"], [], np.random.default_rng(0)
    a = r["act"][:, k] + s0
    base = T.task_mean(a, r["task"], r["t"], r["fold"])
    p = r["img"][:, k] + s0
    for _ in range(NP):
        q = T.partners(r["task"], r["t"], rng)
        out.append(T._corr(da[q >= 0], p[q[q >= 0]] - base[q >= 0]))
    return float(np.mean(out))


gap = lambda da, di, dr, base, i: T._corr(da[i], di[i]) - T._corr(da[i], dr[i])  # noqa: E731
D = {k: deps(r, -1) for k, r in res.items()}
I = {k: ids(r) for k, r in res.items()}

# Recompute with the current code.
R["recompute"] = {k: {"chunks": int(len(r["t"])), "t0_fraction": float(np.mean(r["t"] == 0)),
                      "img": T.boot(lambda i, d=D[k]: T._corr(d[0][i], d[1][i]), r["ep"], NB, 0),
                      "real": T.boot(lambda i, d=D[k]: T._corr(d[0][i], d[2][i]), r["ep"], NB, 0),
                      "null_img": null_img(r, -1, D[k][0])} for k, r in res.items()}

# t = 0 natural branch. Sanity: same imagination and the same first 8 steps in both runs.
byid = {k: {e["id"]: e for e in v} for k, v in eps.items()}
common = sorted(set(byid["A"]) & set(byid["B"]))
R["t0_sanity"] = {
    "pairs": len(common),
    "x0_max_abs": max(float(np.abs(byid["A"][q]["x0"][0].astype(np.float32) - byid["B"][q]["x0"][0]).max()) for q in common),
    "cmd_max_abs": max(float(np.abs(byid["A"][q]["cmd"][0][:8] - byid["B"][q]["cmd"][0][:8]).max()) for q in common),
    "eef_0_8_max_abs_m": max(float(np.abs(byid["A"][q]["eef"][:9] - byid["B"][q]["eef"][:9]).max()) for q in common)}
row0 = {k: {q: i for i, q in enumerate(I[k]) if res[k]["t"][i] == 0} for k in res}
pairs = [q for q in common if q in row0["A"] and q in row0["B"]]
ra, rb = np.array([row0["A"][q] for q in pairs]), np.array([row0["B"][q] for q in pairs])
da_a, di_a = D["A"][0][ra], D["A"][1][ra]
# Same imagined absolute position (run A's readout) against each run's own outcome and task x step base.
da_b, di_b = D["B"][0][rb], res["A"]["img"][ra, -1] + res["B"]["s_eef"][rb] - D["B"][3][rb]
pid = np.arange(len(pairs))
R["t0"] = {"n": len(pairs),
           "corr_A": T.boot(lambda i: T._corr(da_a[i], di_a[i]), pid, NB, 0),
           "corr_B_same_imagination": T.boot(lambda i: T._corr(da_b[i], di_b[i]), pid, NB, 0),
           "delta0": T.boot(lambda i: T._corr(da_b[i], di_b[i]) - T._corr(da_a[i], di_a[i]), pid, NB, 0),
           "act_diff_cm_plus8": float(100 * np.abs(res["A"]["act"][ra, 1] - res["B"]["act"][rb, 1]).max()),
           "steer_cm_plus32_median": float(100 * np.median(np.linalg.norm(
               res["A"]["act"][ra, -1] - res["B"]["act"][rb, -1], axis=-1))),
           "departure_sd_cm_plus32_A": float(100 * np.nanstd(da_a))}

# Phase-matched and all-chunk paired comparisons (B minus A).
mB = res["B"]["t"] % 32 == 0
for name, sel in (("matched", mB), ("all", np.ones_like(mB))):
    # Bootstrap rows come with repeats; filter them with the mask so repeats survive.
    R[name] = {"chunks_B": int(sel.sum()),
               "gap_A": T.boot(lambda i: gap(*D["A"], i), res["A"]["ep"], NB, 0),
               "gap_B": T.boot(lambda j, s=sel: gap(*D["B"], j[s[j]]), res["B"]["ep"], NB, 0),
               "delta_gap": paired_boot(lambda i, j, s=sel: gap(*D["B"], j[s[j]]) - gap(*D["A"], i), I["A"], I["B"]),
               "delta_img": paired_boot(lambda i, j, s=sel: T._corr(D["B"][0][j[s[j]]], D["B"][1][j[s[j]]])
                                        - T._corr(D["A"][0][i], D["A"][1][i]), I["A"], I["B"])}

# Horizon curve and departure variance.
R["horizon"] = {}
for k, r in res.items():
    rows = []
    for j, off in enumerate(r["offs"]):
        da, di, dr, _ = deps(r, j)
        rows.append({"offset": int(off), "img": T._corr(da, di), "real": T._corr(da, dr), "gap": T._corr(da, di) - T._corr(da, dr),
                     "null_img": null_img(r, j, da), "departure_var_cm2": float(1e4 * np.nanmean(np.nanvar(da, 0)))})
    R["horizon"][k] = rows

# Extras: sibling seed, own plan, small groups, score difference.
R["extras"] = {}
for k, r in res.items():
    s0 = r["s_eef"]
    da, di, dr, base = D[k]
    n_other = np.array([((r["task"] == r["task"][i]) & (r["t"] == r["t"][i]) & (r["fold"] != r["fold"][i])).sum()
                        for i in range(len(s0))])
    big = n_other >= 4
    plan = T._cos(r["img"][:, -1], r["cmd"][:, -1])
    R["extras"][k] = {"img_vs_sib_departure_corr": T._corr(di, r["sib"][:, -1] + s0 - base),
                      "img_vs_plan_cos": float(np.nanmean(plan)),
                      "img_vs_plan_cos_t_mod_32_0": float(np.nanmean(plan[r["t"] % 32 == 0])),
                      "groups_ge4_fraction": float(big.mean()),
                      "groups_ge4_img": T._corr(da[big], di[big]), "groups_ge4_real": T._corr(da[big], dr[big])}
nA, nB = R["recompute"]["A"]["null_img"], R["recompute"]["B"]["null_img"]
score = lambda d, i, n: (T._corr(d[0][i], d[1][i]) - n) / (T._corr(d[0][i], d[2][i]) - n)  # noqa: E731  (n fixed)
R["score_diff_A_minus_B"] = paired_boot(lambda i, j: score(D["A"], i, nA) - score(D["B"], j, nB), I["A"], I["B"])
R["score"] = {"A": score(D["A"], np.arange(len(I["A"])), nA), "B": score(D["B"], np.arange(len(I["B"])), nB)}

# ---------------------------------------------------------------------------
# Per-replan offsets and the factors that go with them.
# offset = |imagined - real-frame readout| in cm at the same future moment: the readout's shared bias cancels.
# Also |imagined - actual|, |real - actual| (readout floor), lead along the actual path, and best time shift.


def success_by_id(root):
    """Episode id -> success from the runner JSON next to each traj/ folder (episode k = k-th trial)."""
    out = {}
    for f in Path(root).rglob("libero_*.json"):
        if not (f.parent / "traj").is_dir():
            continue
        trials = [e for task in json.loads(f.read_text())["tasks"] for e in task["trials"]]
        for k, e in enumerate(trials):
            out[f"{f.parents[1].name}/ep{k:03d}"] = (bool(e["success"]), int(e["policy_steps"]))
    return out


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    rx, ry = np.argsort(np.argsort(x[ok])), np.argsort(np.argsort(y[ok]))
    return float(np.corrcoef(rx, ry)[0, 1])


def per_replan(r, e_list):
    s0, offs, t = r["s_eef"], r["offs"], r["t"]
    img, real, act = (r[k] + s0[:, None] for k in ("img", "real", "act"))      # [M, H, 3] absolute, metres
    f = {"o_ir": 100 * np.linalg.norm(img - real, axis=-1),                     # [M, H] cm
         "o_ia": 100 * np.linalg.norm(img - act, axis=-1), "o_ra": 100 * np.linalg.norm(real - act, axis=-1)}
    disp = np.linalg.norm(r["act"], axis=-1)                                     # [M, H]
    u = r["act"] / np.maximum(disp, 1e-9)[..., None]
    f["lead_i"] = np.where(disp > 0.01, 100 * ((img - act) * u).sum(-1), np.nan)  # + = imagined ahead on the path
    f["lead_r"] = np.where(disp > 0.01, 100 * ((real - act) * u).sum(-1), np.nan)
    shifts = np.arange(-12, 13)
    best = {k: np.full(img.shape[:2], np.nan) for k in ("shift_i", "shift_r")}
    for i in range(len(t)):
        eef = e_list[r["ep"][i]]["eef"]
        for j, h in enumerate(offs):
            idx = t[i] + h + shifts
            ok = (idx >= 0) & (idx < len(eef))
            for k, p in (("shift_i", img), ("shift_r", real)):
                best[k][i, j] = shifts[ok][np.argmin(np.linalg.norm(eef[idx[ok]] - p[i, j], axis=-1))]
    return f | best


def factors(r, e_list, succ):
    """Per-replan factors; success comes from the runner JSON and must exist for every episode."""
    offs, t = r["offs"], r["t"]
    disp = np.linalg.norm(r["act"], axis=-1)
    ep_len = np.array([len(e_list[e]["eef"]) - 1 for e in r["ep"]])
    wid = [e_list[e]["grip"][:, 0] - e_list[e]["grip"][:, 1] for e in r["ep"]]
    eid = ids(r)
    fac = {"progress": t / ep_len,
           "speed_cm_per_step": np.array([0.0 if ti < 4 else 25 * np.linalg.norm(e_list[e]["eef"][ti] - e_list[e]["eef"][ti - 4])
                                          for e, ti in zip(r["ep"], t)]),             # t = 0: at rest after warmup
           "motion_cm": 100 * disp[:, -1],
           "gripper_event": np.array([float(np.abs(w[ti + offs] - w[ti]).max() > 0.01) for w, ti in zip(wid, t)]),
           "seed_spread_cm": 100 * np.linalg.norm(r["img"] - r["sib"], axis=-1).mean(1),
           "failed": np.array([0.0 if succ[q][0] else 1.0 for q in eid])}
    steps_ok = float(np.mean([succ[e["id"]][1] == len(e["eef"]) - 1 for e in e_list]))
    return fac, steps_ok


def factor_regression(y, fac, task, ep):
    """OLS of y on standardized factors + task fixed effects; cluster bootstrap over episodes; Holm over factors."""
    names = [k for k in fac if np.nanstd(fac[k]) > 0]                   # a constant factor has no coefficient
    z = np.stack([(fac[k] - np.nanmean(fac[k])) / np.nanstd(fac[k]) for k in names], 1)
    tasks = np.unique(task)
    x = np.concatenate([np.ones((len(y), 1)), z, (task[:, None] == tasks[None, 1:]).astype(float)], 1)
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    fit = lambda i: np.linalg.lstsq(x[i][ok[i]], y[i][ok[i]], rcond=None)[0][1:1 + len(names)]  # noqa: E731
    groups = [np.flatnonzero(ep == e) for e in np.unique(ep)]
    rng = np.random.default_rng(0)
    bs = np.stack([fit(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])) for _ in range(NB)])
    est = fit(np.arange(len(y)))
    p = np.minimum(1.0, 2 * np.minimum((bs <= 0).mean(0), (bs >= 0).mean(0)))
    order = np.argsort(p)
    holm = np.empty_like(p)
    holm[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    lo, hi = np.quantile(bs, [0.025, 0.975], axis=0)
    return {k: {"cm_per_sd": float(est[i]), "ci": [float(lo[i]), float(hi[i])], "p_boot": float(p[i]),
                "p_holm": float(holm[i])} for i, k in enumerate(names)} | {"n": int(ok.sum())}


def revisions(r, f_img, e_list):
    """Consecutive plans in one episode that both imagine the same moment: how far the newer one moves, and
    whether it moves closer to where the arm went. The real-frame readout of the same moment gives the floor."""
    s0, offs, t, ep = r["s_eef"], r["offs"], r["t"], r["ep"]
    img, real, act = (r[k] + s0[:, None] for k in ("img", "real", "act"))
    rows = {}
    for e in np.unique(ep):
        ii = np.flatnonzero(ep == e)
        for a in ii:
            for b in ii:
                d = int(t[b] - t[a])
                if not 0 < d < offs[-1]:
                    continue
                for ja, h in enumerate(offs):
                    jb = np.flatnonzero(offs == h - d)
                    if len(jb) == 0:
                        continue
                    jb = int(jb[0])
                    rows.setdefault(d, []).append((e, 100 * np.linalg.norm(img[b, jb] - img[a, ja]),
                                                   100 * np.linalg.norm(real[b, jb] - real[a, ja]),
                                                   100 * (np.linalg.norm(img[a, ja] - act[a, ja]) - np.linalg.norm(img[b, jb] - act[b, jb])),
                                                   100 * np.linalg.norm(act[b, jb] - act[a, ja])))
    out = {}
    for d, v in sorted(rows.items()):
        v = np.array(v)
        e = v[:, 0]
        out[str(d)] = {"n": len(v), "same_moment_actual_diff_cm_max": float(v[:, 4].max()),
                       "revision_img_cm": T.boot(lambda i: float(v[i, 1].mean()), e, NB, 0),
                       "revision_real_floor_cm": T.boot(lambda i: float(v[i, 2].mean()), e, NB, 0),
                       "revision_minus_floor_cm": T.boot(lambda i: float((v[i, 1] - v[i, 2]).mean()), e, NB, 0),
                       "newer_closer_cm": T.boot(lambda i: float(v[i, 3].mean()), e, NB, 0),
                       "newer_closer_fraction": float((v[:, 3] > 0).mean())}
    return out


R["offsets"] = {}
for k, r in res_all.items():
    f = per_replan(r, eps[k])
    fac, steps_ok = factors(r, eps[k], success_by_id(roots[k]))
    ep = r["ep"]
    y = f["o_ir"].mean(1)
    prog_bins = np.digitize(fac["progress"], [0.25, 0.5, 0.75])
    within = np.array([spearman(fac["progress"][ep == e], y[ep == e]) for e in np.unique(ep)])
    within = within[np.isfinite(within)]                                 # one row per episode with >= 3 replans
    R["offsets"][k] = {
        "chunks": int(len(y)), "success_json_matches_steps": steps_ok, "failed_chunk_fraction": float(fac["failed"].mean()),
        "by_horizon": {name: [T.boot(lambda i, j=j: float(np.nanmean(f[name][i, j])), ep, NB, 0) for j in range(len(r["offs"]))]
                       for name in ("o_ir", "o_ia", "o_ra", "lead_i", "lead_r", "shift_i", "shift_r")},
        "offsets_steps": r["offs"].tolist(),
        "by_progress_quarter": [T.boot(lambda i, b=b: float(np.nanmean(y[i][prog_bins[i] == b])), ep, NB, 0) for b in range(4)],
        "by_gripper_event": {str(g): T.boot(lambda i, g=g: float(np.nanmean(y[i][fac["gripper_event"][i] == g])), ep, NB, 0)
                             for g in (0.0, 1.0)},
        "by_outcome": {s: T.boot(lambda i, v=v: float(np.nanmean(y[i][fac["failed"][i] == v])), ep, NB, 0)
                       for s, v in (("success", 0.0), ("failed", 1.0)) if (fac["failed"] == v).any()},
        "within_episode_spearman_progress": (T.boot(lambda i: float(within[i].mean()), np.arange(len(within)), NB, 0)
                                             if len(within) else None),
        "within_episode_n": int(len(within)),
        "seed_spread_vs_offset_corr": T.boot(lambda i: T._corr(fac["seed_spread_cm"][i], y[i]), ep, NB, 0),
        "by_task": {str(q): float(np.nanmean(y[r["task"] == q])) for q in np.unique(r["task"])},
        "factor_regression": factor_regression(y, fac, r["task"], ep)}
    if (np.diff(np.unique(r["t"])) < r["offs"][-1]).any():
        R["offsets"][k]["revisions"] = revisions(r, f, eps[k])

# The same imagined positions (t = 0, run A's readout) against the two executed futures, at every horizon:
# how far replanning every 8 steps moves the arm away from (or toward) what was imagined. +4 and +8 must be 0.
img0 = res["A"]["img"][ra] + res["A"]["s_eef"][ra][:, None]                    # [P, H, 3]
act0 = {k: res[k]["act"][rr] + res[k]["s_eef"][rr][:, None] for k, rr in (("A", ra), ("B", rb))}
err0 = {k: 100 * np.linalg.norm(img0 - a, axis=-1) for k, a in act0.items()}  # [P, H] cm
R["t0_offsets"] = {"offsets_steps": res["A"]["offs"].tolist(),
                   "err_A_cm": [float(v) for v in err0["A"].mean(0)], "err_B_cm": [float(v) for v in err0["B"].mean(0)],
                   "err_B_minus_A_cm": [T.boot(lambda i, j=j: float((err0["B"][i, j] - err0["A"][i, j]).mean()), pid, NB, 0)
                                        for j in range(err0["A"].shape[1])],
                   "arm_moved_cm": [float(v) for v in 100 * np.linalg.norm(act0["B"] - act0["A"], axis=-1).mean(0)]}

out_path.write_text(json.dumps(R, indent=2))
print(json.dumps(R, indent=2), flush=True)
