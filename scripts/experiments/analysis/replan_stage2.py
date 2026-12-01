"""Replan study, stage 2 analysis: the same forecast scored against two futures, at every interval.

    python replan_stage2.py <out json> <n_boot> <n_perm> <run A dir: replan 32> <run B dir: replan 8> <fork dir of B>

Definitions (positions in metres; h = +4 ... +32 env steps after the replan; per analyzed replan-8 chunk i):
  img_i(h)   imagined EEF position: probe readout of the forecast + start position s_i
  exec_i(h)  actual EEF position under replanning (recorded)
  full_i(h)  EEF position when that forecast's own 32-step plan ran from the same simulator state (replan_fork.py)
  base_i(h)  usual executed position: mean of exec over other-fold chunks of the same task at the same step
  departures: e = exec - base, f = full - base, m = img - base  (one base for all three, so m is the same in both)
  corr(a, b) = traj._corr: Pearson over all chunks and xyz with one pooled mean (the frozen round-2 metric);
  corr_axes(a, b) = mean over x, y, z of per-axis Pearson (does not let per-axis mean shifts count as covariance).
Per interval, all paired on the same chunks (only the future differs).
  PRIMARY (changed 2026-11-21, before any fork data; review found the 0.5 rule below is not the no-information
  point): within each group (task, replan step) centre y = img - exec, d = full - exec, w = exec - start (rows
  alone in their group become 0), then pooled least squares over chunks and xyz: y = alpha d + gamma w. This is the
  model, in displacements from the chunk's start (the start is shared by all three, so absolute positions would
  credit it to "what replanning did"), img - base = alpha (full - base) + beta (exec - base) + noise with
  beta = 1 + gamma - alpha:
    alpha = weight on the forecast's own plan, beta = weight on what replanning did. No information -> 0, 0;
    own plan -> 1, 0; replanned outcome -> 0, 1; a readout gain g scales both. contrast = alpha - beta.
  References: the same fit with the real-frame readout (beta_real = probe gain on what happened, alpha_real ~ 0),
  and a permutation null: imagined displacements shuffled uniformly within (task, step) groups, on each chunk's own
  start (mean ~0, 0; a derangement would give -1/(n-1) after centring).
  Call at +32: "follows its own plan" if contrast 95% CI > 0; "anticipates later plans" if < 0; else inconclusive.
Continuity columns (not tested). With v = full - exec:
  toward(h)    = sum_i <img_i - exec_i, v_i> / sum_i |v_i|^2
                 where the forecast sits on the line from what replanning did (0) to its own plan's outcome (1).
                 The start position cancels, and additive readout noise independent of v only adds variance.
                 Weighted by |v|^2, so chunks where later plans barely moved the arm count little.
  toward_null  = the same with img from a partner chunk (another episode, same task and step): what task-typical
                 structure alone gives (e.g. every plan goes further than replanning does).
  specific(h)  = toward - toward_null                              the episode-specific part
  offset_cm    = mean |img - exec|, mean |img - full|; floor_cm = mean |real - exec| (readout error on real frames)
  moved_cm     = median |v|                                         how far later plans moved the arm
  d_corr, d_corr_axes = corr(m, f) - corr(m, e) with e, f, m departures from one base (usual executed position):
                 the frozen round-2 metric, for continuity only; the start position is shared on both sides, which
                 inflates both correlations and shrinks their difference (seen in the known-answer test).
  drop(h)      = offset(h) - offset(h - 4)                          > 0: the forecast is further off than 4 steps earlier
Sanity: full == exec at +4 and +8 (both ran the same steps): v = 0, toward undefined, every d = 0.
Intervals: bootstrap over episodes, resampled within task (stratified; 10 episodes per task covers ~94% at nominal
95%), centring, base and partner maps held fixed; two-sided percentile p; Holm over h > 8 for the contrast.
Superseded rule (2026-11-20): toward 95% CI vs 0.5 plus specific CI > 0. It calls a no-information forecast
"anticipates" whenever replanning narrows the spread (stage2_known_answer.py case 6).
t = 0: the first forecast is identical in A and B (same observation and seed); A ran its whole plan, B replanned:
  toward0(h) = sum <img0 - eB, eA - eB> / sum |eA - eB|^2 with A's readout of the shared forecast.
"""
import json
import sys
from pathlib import Path

import numpy as np

import wam_interp.experiments.traj as T

LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def corr_axes(a, b):
    out = []
    for d in range(a.shape[-1]):
        ok = np.isfinite(a[:, d]) & np.isfinite(b[:, d])
        out.append(np.corrcoef(a[ok, d], b[ok, d])[0, 1])
    return float(np.mean(out))


def base_of(r, k):
    """Usual executed position at horizon index k (other folds, same task and step) [M, 3]."""
    return T.task_mean(r["act"][:, k] + r["s_eef"], r["task"], r["t"], r["fold"])


def strat_boot(fn, ep, task, nb):
    """Estimate, 95%/90% percentile CIs and two-sided p; resample episodes within each task."""
    by_task = {}
    for e, q in zip(ep, task):
        by_task.setdefault(q, set()).add(e)
    rows = {e: np.flatnonzero(ep == e) for e in np.unique(ep)}
    pools = [sorted(v) for v in by_task.values()]
    rng, stats = np.random.default_rng(0), []
    for _ in range(nb):
        pick = [p[j] for p in pools for j in rng.integers(0, len(p), len(p))]
        stats.append(fn(np.concatenate([rows[e] for e in pick])))
    s = np.asarray(stats, float)
    dropped = int((~np.isfinite(s)).sum())
    s = s[np.isfinite(s)]
    est = float(fn(np.arange(len(ep))))
    if not len(s):                                     # undefined, e.g. toward() when the two futures never differ
        return {"est": est, "ci95": [np.nan, np.nan], "ci90": [np.nan, np.nan], "p": np.nan, "undefined": True,
                "n_dropped": dropped}
    return {"est": est, "ci95": np.quantile(s, [0.025, 0.975]).tolist(),
            "ci90": np.quantile(s, [0.05, 0.95]).tolist(),
            "p": float(min(1.0, 2 * min(np.mean(s <= 0), np.mean(s >= 0)))), "n_dropped": dropped}


def partner_null(r, e, m, n_perm):
    """corr(e_i, m_partner(i)) with a partner from another episode, same task and step."""
    rng, out = np.random.default_rng(0), []
    for _ in range(n_perm):
        q = T.partners(r["task"], r["t"], rng)
        out.append(T._corr(e[q >= 0], m[q[q >= 0]]))
    return float(np.mean(out))


def holm(ps):
    order, m, adj, running = np.argsort(ps), len(ps), [0.0] * len(ps), 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[idx]))
        adj[idx] = running
    return adj


def toward(img, exe, own):
    """sum <img - exe, own - exe> / sum |own - exe|^2 over rows with finite values."""
    v, w = own - exe, img - exe
    ok = np.isfinite(v).all(1) & np.isfinite(w).all(1)
    den = float((v[ok] ** 2).sum())
    return float((w[ok] * v[ok]).sum() / den) if den > 0 else float("nan")


def centered(x, task, t):
    """x [M, 3] minus its mean over finite rows of the same (task, replan step); non-finite rows and rows alone in
    their group -> 0."""
    ok = np.isfinite(x).all(1)
    out, key = np.zeros_like(x), task.astype(np.int64) * 1_000_000 + t
    for g in np.unique(key[ok]):
        i = ok & (key == g)
        out[i] = x[i] - x[i].mean(0)
    return out


def weights(y, d, w, i):
    """Pooled least squares y = alpha d + gamma w over rows i and xyz -> (alpha, beta = 1 + gamma - alpha)."""
    S = np.array([[(d[i] * d[i]).sum(), (d[i] * w[i]).sum()], [(d[i] * w[i]).sum(), (w[i] * w[i]).sum()]])
    alpha, gamma = np.linalg.solve(S, np.array([(d[i] * y[i]).sum(), (w[i] * y[i]).sum()]))
    return float(alpha), float(1 + gamma - alpha)


def perm_maps(task, t, n, seed=1):
    """n index maps, each a uniform random permutation within every (task, step) group."""
    rng, key, out = np.random.default_rng(seed), task.astype(np.int64) * 1_000_000 + t, []
    groups = [np.flatnonzero(key == g) for g in np.unique(key)]
    for _ in range(n):
        q = np.arange(len(t))
        for g in groups:
            q[g] = rng.permutation(g)
        out.append(q)
    return out


def plan_weights(r, im, ex, fu, nb, maps):
    """alpha, beta, contrast with intervals, plus the real-frame and partner references (see module doc)."""
    task, t, s0 = r["task"], r["t"], r["s_eef"]
    ok = np.isfinite(im).all(1) & np.isfinite(ex).all(1) & np.isfinite(fu).all(1)
    nanify = lambda x: np.where(ok[:, None], x, np.nan)  # noqa: E731
    y, d, w = (centered(nanify(x), task, t) for x in (im - ex, fu - ex, ex - s0))
    if not (d * d).sum() > 0:
        raise ValueError("own plan == executed outcome after centring: fork identical to the recording?")
    bt = lambda fn: strat_boot(fn, r["ep"], r["task"], nb)  # noqa: E731
    out = {"alpha": bt(lambda i: weights(y, d, w, i)[0]), "beta": bt(lambda i: weights(y, d, w, i)[1]),
           "contrast": bt(lambda i: np.subtract(*weights(y, d, w, i))),
           "corr_d_w": float((d * w).sum() / np.sqrt((d * d).sum() * (w * w).sum()))}
    real = r["real_abs"]
    out["real_frame"] = dict(zip(("alpha", "beta"), weights(centered(nanify(real - ex), task, t), d, w,
                                                            np.arange(len(ex)))))
    null = np.array([weights(centered(nanify(r["img_disp"][q] + s0 - ex), task, t), d, w, np.arange(len(ex)))
                     for q in maps])                                              # [n_perm, 2]
    out["perm_null"] = {"alpha": float(null[:, 0].mean()), "beta": float(null[:, 1].mean()),
                        "contrast_q95": np.quantile(null[:, 0] - null[:, 1], [0.025, 0.975]).tolist()}
    share = np.bincount(r["ep"], weights=(d * d).sum(1)) / (d * d).sum()
    top = np.argsort(share)[::-1][:3]
    keep = np.flatnonzero(~np.isin(r["ep"], top))
    out["leverage"] = {"max_episode_share": float(share.max()), "top3_share": float(share[top].sum()),
                       "contrast_without_top3": float(np.subtract(*weights(y, d, w, keep)))}
    return out


def partner_maps(r, n):
    rng = np.random.default_rng(1)
    return [T.partners(r["task"], r["t"], rng) for _ in range(n)]


def toward_null(img, exe, own, maps, i):
    """toward() with each row's img replaced by its partner's (rows i; partner maps fixed on the full sample)."""
    out = []
    for q in maps:
        j = i[q[i] >= 0]
        out.append(toward(img[q[j]], exe[j], own[j]))
    return float(np.nanmean(out))


def interval_table(r, full, nb, n_perm, executed):
    """r: analyzed run (keys act, img, real, s_eef, task, t, fold, ep, offs); full: [M, H, 3] displacement;
    executed: steps each forecast ran under replanning (up to there full == exec by construction)."""
    rows, maps = [], partner_maps(r, n_perm)
    for k, h in enumerate(r["offs"]):
        s0, base = r["s_eef"], base_of(r, k)
        ex, fu, im = r["act"][:, k] + s0, full[:, k] + s0, r["img"][:, k] + s0
        e, f, m = ex - base, fu - base, im - base
        err_e, err_f = 100 * np.linalg.norm(im - ex, axis=-1), 100 * np.linalg.norm(im - fu, axis=-1)
        bt = lambda fn: strat_boot(fn, r["ep"], r["task"], nb)  # noqa: E731
        moved = 100 * np.linalg.norm(fu - ex, axis=-1)
        row = {"h": int(h), "n": int(np.isfinite(f).all(1).sum()),
               "moved_cm_median": float(np.nanmedian(moved)), "moved_cm_mean": float(np.nanmean(moved)),
               "offset_cm_exec": float(np.nanmean(err_e)), "offset_cm_full": float(np.nanmean(err_f)),
               "floor_cm": float(np.nanmean(100 * np.linalg.norm(r["real"][:, k] + s0 - ex, axis=-1))),
               "corr_exec": T._corr(e, m), "corr_full": T._corr(f, m),
               "d_corr": bt(lambda i: T._corr(f[i], m[i]) - T._corr(e[i], m[i])),
               "d_corr_axes": bt(lambda i: corr_axes(f[i], m[i]) - corr_axes(e[i], m[i]))}
        if h > executed:
            idx = np.arange(len(ex))
            ref = {"real_abs": r["real"][:, k] + s0, "img_disp": r["img"][:, k]}
            row["weights"] = plan_weights({**r, **ref}, im, ex, fu, nb, perm_maps(r["task"], r["t"], n_perm))
            row["toward"] = bt(lambda i: toward(im[i], ex[i], fu[i]))
            row["toward_null"] = toward_null(im, ex, fu, maps, idx)
            row["specific"] = bt(lambda i: toward(im[i], ex[i], fu[i]) - toward_null(im, ex, fu, maps, i))
        if rows:
            p = rows[-1]
            row["drop_cm"] = {"exec": row["offset_cm_exec"] - p["offset_cm_exec"],
                              "full": row["offset_cm_full"] - p["offset_cm_full"]}
        rows.append(row)
    late = [x for x in rows if x["h"] > 8 and "weights" in x and not x["weights"]["contrast"].get("undefined")]
    for x, a in zip(late, holm([x["weights"]["contrast"]["p"] for x in late])):
        x["weights"]["contrast"]["p_holm"] = a
    return rows


def decide(row):
    if "weights" not in row:
        return {"call": "undefined: later plans never moved the arm at +32"}
    wt = row["weights"]
    lo, hi = wt["contrast"]["ci95"]
    call = "follows its own plan" if lo > 0 else "anticipates later plans" if hi < 0 else "inconclusive"
    return {"call": call, "alpha": wt["alpha"], "beta": wt["beta"], "contrast": wt["contrast"],
            "real_frame": wt["real_frame"], "perm_null": wt["perm_null"], "leverage": wt["leverage"]}


def main():
    out_path, nb, n_perm = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    run_a, run_b, fork = Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])
    A = T.analyze(T.load_episodes(run_a), n_folds=5, lams_rel=LAMS)
    B = T.analyze(T.load_episodes(run_b), n_folds=5, lams_rel=LAMS)
    offs = [int(o) for o in B["offs"]]
    ids_b = np.array([B["episodes"][e] for e in B["ep"]])
    ids_a = np.array([A["episodes"][e] for e in A["ep"]])

    full, start_dev, cache = np.full_like(B["act"], np.nan), [], {}
    for i, (q, t) in enumerate(zip(ids_b, B["t"])):
        if q not in cache:
            with np.load(fork / f"{q}.npz") as f:
                cache[q] = (f["t"], f["full"])
        ft, fp = cache[q]
        (j,) = np.flatnonzero(ft == t)
        start_dev.append(float(np.abs(fp[j, 0] - B["s_eef"][i]).max()))
        full[i] = fp[j, offs] - B["s_eef"][i]

    R = {"runs": {"A": str(run_a), "B": str(run_b), "fork": str(fork)}, "chunks": int(len(ids_b))}
    executed = int(np.min(np.diff(np.unique(B["t"]))))                     # replan interval of run B
    rows = interval_table(B, full, nb, n_perm, executed)
    R["executed_steps"] = executed
    R["primary_plus32"] = decide(rows[-1])
    R["by_interval"] = rows

    # Sanity: fork start == recording; full == exec where both ran the same steps; fork's t=0 plan vs run A's
    # recorded first chunk (same commands if both runs' first chunks match; GPU types differ, so reported only).
    r0a = {q: i for i, q in enumerate(ids_a) if A["t"][i] == 0}
    r0b = {q: i for i, q in enumerate(ids_b) if B["t"][i] == 0}
    pairs = sorted(set(r0a) & set(r0b))
    ia, ib = np.array([r0a[q] for q in pairs]), np.array([r0b[q] for q in pairs])
    R["sanity"] = {"fork_start_vs_recorded_m": max(start_dev),
                   "full_vs_exec_m": {h: float(np.nanmax(np.abs(full[:, k] - B["act"][:, k]))) for k, h in enumerate(offs)},
                   "d_corr_at_4_8": [rows[0]["d_corr"]["est"], rows[1]["d_corr"]["est"]],
                   "toward_undefined_at_4_8": ["toward" not in rows[0], "toward" not in rows[1]],
                   "fork_t0_vs_A_recorded_m": float(np.nanmax(np.abs(full[ib] - A["act"][ia]))),
                   "t0_same_start_m": float(np.abs(A["s_eef"][ia] - B["s_eef"][ib]).max())}

    # Run A (replan 32): its forecast's own plan always ran; reference curve (other chunk population).
    R["A_by_interval"] = []
    for k, h in enumerate(offs):
        s0, base = A["s_eef"], base_of(A, k)
        e, m = A["act"][:, k] + s0 - base, A["img"][:, k] + s0 - base
        R["A_by_interval"].append({"h": h, "corr": T._corr(e, m), "corr_axes": corr_axes(e, m),
                                   "real_frame": T._corr(e, A["real"][:, k] + s0 - base),
                                   "null": partner_null(A, e, m, n_perm)})

    # Same first forecast against both runs' outcomes, one base (B's), A's readout of the shared forecast.
    pid, task0 = np.arange(len(pairs)), B["task"][ib]
    R["t0"] = {"n": len(pairs), "by_interval": []}
    for k, h in enumerate(offs):
        base = base_of(B, k)[ib]
        s0 = B["s_eef"][ib]
        m0 = A["img"][ia, k] + s0 - base
        ea, eb = A["act"][ia, k] + s0 - base, B["act"][ib, k] + s0 - base
        R["t0"]["by_interval"].append({
            "h": h, "corr_vs_A": T._corr(ea, m0), "corr_vs_B": T._corr(eb, m0),
            "d0_corr": strat_boot(lambda i: T._corr(eb[i], m0[i]) - T._corr(ea[i], m0[i]), pid, task0, nb),
            "toward0": strat_boot(lambda i: toward(m0[i], eb[i], ea[i]), pid, task0, nb) if h > executed else None,
            "outcome_diff_cm_median": float(np.median(100 * np.linalg.norm(ea - eb, axis=-1)))})

    out_path.write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=2), flush=True)


if __name__ == "__main__":
    main()
