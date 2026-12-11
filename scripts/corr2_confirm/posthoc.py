"""CORR2 post hoc 1 and 2 (corr2.md "Pilot read 2026-12-06", pre-stated 02:15). Leads only, never headlines.

  python posthoc.py EPISODES_DIR MEASURES_DIR [BRREAL_DIR] -> json on stdout

P1 instrument-matched trajectory comparison: every predictor and the truth go through the same tracker on frames.
P2 natural experiment: raw slope (no correction), per-state seed spreads, and (with BRREAL_DIR) the slope corrected
with the within-state tracker noise measured on the real branch frames.
"""
import json
import sys
from pathlib import Path

import numpy as np
from einops import rearrange, repeat

from corr2 import stats, traj
from corr2.load import episode, grid, project
from corr2.run import load_measures


def matched(ep, pool, c, offs):
    """Nearest state among other same-task episodes' chunk starts that hold frames at the same offsets:
    (episode, chunk, frame indices)."""
    best = None
    for o in pool:
        for c2 in range(len(o.t0)):
            off2 = list(o.it[c2] - o.t0[c2])
            if not set(offs) <= set(off2):
                continue
            d = np.linalg.norm(o.state[o.t0[c2]] - ep.state[ep.t0[c]])
            if best is None or d < best[0]:
                best = (d, o, c2, [off2.index(x) for x in offs])
    if best is None:
        raise ValueError(f"{ep.stem}: no chunk start of another task episode holds these offsets")
    return best[1:]


def p1_rows(ep, ms, pool):
    """Per primary chunk (c >= 1): ADE of each predictor against tracked-real truth and against sim truth."""
    out = {}
    for c in range(1, len(ep.t0)):
        g, t = grid(ep)[c], ep.t0[c]
        ts = ep.it[c][g]
        offs = ts - t
        o, c2, idx = matched(ep, pool, c, offs)
        m2 = ms[o.stem]
        f0 = ms[ep.stem]["tr_real"][c, 0, 0]  # [2] tracked frame 0
        tracked = {"imag": ms[ep.stem]["tr_imag"][c, g, 0], "floor": ms[ep.stem]["tr_rt"][c, g, 0],
                   "stationary": repeat(f0, "xy -> n xy", n=len(ts)),
                   "nearest": f0 + m2["tr_real"][c2, idx, 0] - m2["tr_real"][c2, 0, 0]}
        near_sim, _ = traj.nearest(ep, pool, t, offs)
        sim = {"imag": tracked["imag"], "nearest_any_step": project(near_sim, ep.cam),
               "nearest_chunk_start": project(ep.eef[t] + o.eef[o.t0[c2] + offs] - o.eef[o.t0[c2]], ep.cam)}
        truth = {"tracked": ms[ep.stem]["tr_real"][c, g, 0], "sim": project(ep.eef[ts], ep.cam)}
        for ref, preds in (("tracked", tracked), ("sim", sim)):
            for k, p in preds.items():
                out.setdefault(f"{ref}:{k}", []).append(traj.ade(ts, p, truth[ref])[0])
    return {k: float(np.mean(v)) for k, v in out.items()}


def boot(eps, vals):
    return stats.boot(vals, [e.cluster for e in eps], [e.task for e in eps])


def p1(S, ms):
    per = [p1_rows(e, ms, [o for o in S if o.task == e.task and o.stem != e.stem]) for e in S]
    out = {k: boot(S, [r[k] for r in per]) for k in per[0]}
    for ref, nulls in (("tracked", ("stationary", "nearest")), ("sim", ("nearest_any_step", "nearest_chunk_start"))):
        for k in nulls:
            d = boot(S, [r[f"{ref}:{k}"] - r[f"{ref}:imag"] for r in per])
            out[f"{ref}:{k}_minus_imag"] = d | {"claim_ci_excludes_0": d["ci"][0] > 0}
    return out


def spreads(ep, ms):
    """Per branched state: mean over action seeds of the SD across video seeds (px, per axis averaged) of the
    imagined endpoint (tracked) and the executed endpoint (sim)."""
    rows = []
    for c, bs in traj.states(ep).items():
        x, y = ms["tr_br"][bs, -1, 0], project(ep.br_eef[bs, -1], ep.cam)  # [n_b, 2]
        a = ep.br_aseed[bs]
        rows.append([np.mean([v[a == s].std(0, ddof=1).mean() for s in np.unique(a)]) for v in (x, y)])
    return np.asarray(rows)  # [n_states, 2]


def slope(sums, rel):  # sums [R, A * 3] -> [R], as run.natural_result
    s = rearrange(sums, "r (a k) -> r a k", k=3)
    return (s[..., 0] / s[..., 1] / rel).mean(1)


def p2(S, ms, br):
    eps = [e for e in S if len(e.br_c)]
    rows = [traj.natural(e, ms[e.stem]) for e in eps]  # [n_states, A, 3] each
    parts = np.stack([rearrange(r.sum(0), "a k -> (a k)") for r in rows])
    cl, st = [e.cluster for e in eps], [e.task for e in eps]
    A = rows[0].shape[1]
    sp = [spreads(e, ms[e.stem]) for e in eps]
    out = {"n_states": int(sum(len(r) for r in rows)),
           "slope_raw": stats.boot_sums(parts, cl, st, lambda s: slope(s, np.ones(A))),
           "imag_endpoint_sd_px": boot(eps, [s[:, 0].mean() for s in sp]),
           "exec_endpoint_sd_px": boot(eps, [s[:, 1].mean() for s in sp])}
    if br is None:
        return out
    ss, dof = 0.0, 0
    for e in eps:
        err = br[e.stem][:, -1, 0] - project(e.br_eef[:, -1], e.cam)  # [B, 2] tracker error on real branch endpoints
        for c, bs in traj.states(e).items():
            for s in np.unique(e.br_aseed[bs]):
                k = bs[e.br_aseed[bs] == s]
                ss += ((err[k] - err[k].mean(0)) ** 2).sum()
                dof += 2 * (len(k) - 1)
    noise = ss / dof
    tot = rearrange(parts.sum(0), "(a k) -> a k", k=3)  # [A, 3]
    rel = 1 - noise * tot[:, 2] / tot[:, 1]
    out |= {"within_state_noise_px2": float(noise), "reliability": rel.tolist()}
    if (rel > 0).all():
        out["slope_corrected"] = stats.boot_sums(parts, cl, st, lambda s: slope(s, rel))
    return out


def main(ep_dir, m_dir, br_dir):
    S = [episode(f) for f in sorted(ep_dir.glob("*.npz"))]
    ms = {e.stem: load_measures(m_dir / f"{e.stem}.npz", e) for e in S}
    br = None
    if br_dir is not None:
        br = {e.stem: np.load(br_dir / f"{e.meta['model']}_{e.stem}.npz")["tr_br_real"] for e in S}
    print(json.dumps({"model": S[0].meta["model"], "n_episodes": len(S), "p1": p1(S, ms), "p2": p2(S, ms, br)}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)


def own_plan_image(ep):
    """C2 (corr2.md CONF1): per branched state and action seed, crossed - matched mean squared pixel difference
    between imagined and real endpoint frames, in a W / 8 crop centered on the mean projected executed endpoint.
    Also the real-real difference across video seeds (how much the executions differ in the same crop).
    Returns [n_states * A, 2] (crossed - matched, real-real)."""
    from corr2.load import frames
    F, W, H = ep.it.shape[1], ep.cam["W"], ep.cam["H"]
    with np.load(ep.meta["_path"], allow_pickle=True) as z:
        real = rearrange(z["br_real_jpg"], "(b f) -> b f", f=F)[:, -1]  # [B]
    imag = ep.br_jpg[:, -1]
    h = W // 16
    out = []
    for c, bs in traj.states(ep).items():
        for s in np.unique(ep.br_aseed[bs]):
            k = bs[ep.br_aseed[bs] == s]
            x, y = np.round(project(ep.br_eef[k, -1], ep.cam).mean(0)).astype(int)
            x, y = np.clip(x, h, W - h), np.clip(y, h, H - h)
            I = frames(imag[k], ep.cam)[:, y - h:y + h, x - h:x + h].astype(float)  # [n, 2h, 2h, 3]
            R = frames(real[k], ep.cam)[:, y - h:y + h, x - h:x + h].astype(float)
            d = ((I[:, None] - R[None]) ** 2).mean((2, 3, 4))  # [n_v, n_w]
            rr = ((R[:, None] - R[None]) ** 2).mean((2, 3, 4))
            off = ~np.eye(len(k), dtype=bool)
            out.append((d[off].mean() - np.diag(d).mean(), rr[off].mean()))
    return np.asarray(out)


def c2(S):
    eps = [e for e in S if len(e.br_c)]
    per = [own_plan_image(e) for e in eps]
    d = boot(eps, [p[:, 0].mean() for p in per])
    return {"n_states_x_aseed": int(sum(len(p) for p in per)),
            "crossed_minus_matched": d | {"claim_ci_excludes_0": d["ci"][0] > 0},
            "real_real_msd": boot(eps, [p[:, 1].mean() for p in per]),
            "frac_positive": float(np.mean(np.concatenate([p[:, 0] for p in per]) > 0))}


TAU, SESOI = 2.0, 0.5  # CONF1 C1: clean-chunk tracker limit (px, set on the pilot) and smallest effect of interest (px)


def c1(S, ms):
    """CONF1 C1: on clean chunks (tracker on real frames within TAU of the projected sim EEF at every latent-end
    frame; selection uses no imagined content), ADE vs sim truth of the tracked imagination and of each null."""
    per, eps, dropped, n_clean, n_all = [], [], [], 0, 0
    for e in S:
        pool = [o for o in S if o.task == e.task and o.stem != e.stem]
        rows = []
        for c in range(1, len(e.t0)):
            ts, truth, preds, _ = traj.predictions(e, ms[e.stem], pool, c)
            n_all += 1
            if np.linalg.norm(ms[e.stem]["tr_real"][c, grid(e)[c], 0] - truth, axis=1).max() <= TAU:
                rows.append([traj.ade(ts, preds[k], truth)[0] for k in ("imag", *traj.NULLS)])
        if rows:
            per.append(np.mean(rows, 0)); eps.append(e); n_clean += len(rows)
        else:
            dropped.append(e.stem)
    per = np.asarray(per)  # [n_eps, 1 + n_nulls]
    out = {"tau_px": TAU, "sesoi_px": SESOI, "n_episodes": len(eps), "dropped_no_clean_chunk": dropped,
           "n_clean_chunks": n_clean, "n_chunks": n_all, "imag": boot(eps, per[:, 0])}
    for i, k in enumerate(traj.NULLS, 1):
        d = boot(eps, per[:, i] - per[:, 0])
        lo, hi = d["ci"]
        out[k] = boot(eps, per[:, i])
        out[f"{k}_minus_imag"] = d | {"verdict": "beyond" if lo > 0 and d["value"] >= SESOI
                                      else "absent" if -SESOI < lo and hi < SESOI else "inconclusive"}
    return out
