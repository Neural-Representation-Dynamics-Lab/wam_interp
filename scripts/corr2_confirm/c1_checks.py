"""Red-team checks for CONF1 C1 on pilot data. python redteam/c1_checks.py EP_DIR MEAS_DIR [BRREAL_DIR]"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from corr2 import stats, traj
from corr2.load import episode, grid, project
from corr2.run import load_measures

TAU = 2.0


def load(ep_dir, m_dir):
    S = [episode(f) for f in sorted(Path(ep_dir).glob("*.npz"))]
    return S, {e.stem: load_measures(Path(m_dir) / f"{e.stem}.npz", e) for e in S}


def near(ep, pool, t, offs, feat):
    """traj.nearest with a chosen state feature function feat(ep) -> [T, d]; returns (pred [n,3], dist)."""
    best = None
    q = feat(ep)[t]
    for o in pool:
        d = np.linalg.norm(feat(o)[: o.T - offs.max()] - q, axis=1)
        m = int(np.argmin(d))
        if best is None or d[m] < best[0]:
            best = (d[m], o, m)
    d, o, m = best
    return ep.eef[t] + o.eef[m + offs] - o.eef[m], d


def vel(e, k=4):
    v = np.zeros_like(e.eef)
    v[k:] = e.eef[k:] - e.eef[:-k]
    return v


FEATS = {
    "frozen(eef+grip+obj)": lambda e: e.state,
    "eef_only": lambda e: e.eef,
    "eef+grip": lambda e: e.state[:, :5],
    "frozen+vel4x4": lambda e: np.concatenate([e.state, 4 * vel(e)], 1),  # displacement over 4 steps, x4 weight
    "frozen+vel4x10": lambda e: np.concatenate([e.state, 10 * vel(e)], 1),
}


def boot(eps, v):
    return stats.boot(v, [e.cluster for e in eps], [e.task for e in eps])


def rows(S, ms, pools, feats):
    """Per episode: clean-chunk mean ADE of imag and each null; plus clean / non-clean chunk descriptors."""
    per, eps, desc = [], [], {"clean": [], "other": []}
    for e in S:
        r = []
        for c in range(1, len(e.t0)):
            g, t = grid(e)[c], e.t0[c]
            ts = e.it[c][g]
            offs = ts - t
            truth = project(e.eef[ts], e.cam)
            clean = np.linalg.norm(ms[e.stem]["tr_real"][c, g, 0] - truth, axis=1).max() <= TAU
            stat = traj.ade(ts, np.repeat(project(e.eef[t], e.cam)[None], len(ts), 0), truth)[0]
            nfro, dist = near(e, pools[e.stem], t, offs, FEATS["frozen(eef+grip+obj)"])
            desc["clean" if clean else "other"].append(
                (stat, traj.ade(ts, project(nfro, e.cam), truth)[0], dist,
                 traj.ade(ts, ms[e.stem]["tr_imag"][c, g, 0], truth)[0]))
            if not clean:
                continue
            row = [traj.ade(ts, ms[e.stem]["tr_imag"][c, g, 0], truth)[0]]
            for f in feats:
                row.append(traj.ade(ts, project(near(e, pools[e.stem], t, offs, FEATS[f])[0], e.cam), truth)[0])
            r.append(row)
        if r:
            per.append(np.mean(r, 0)); eps.append(e)
    return np.asarray(per), eps, {k: np.asarray(v) for k, v in desc.items()}


def fmt(b):
    return f"{b['value']:+.2f} [{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}]"


def main(ep_dir, m_dir, br_dir=None):
    S, ms = load(ep_dir, m_dir)
    out = {"model": S[0].meta["model"]}
    full = {e.stem: [o for o in S if o.task == e.task and o.stem != e.stem] for e in S}
    feats = list(FEATS)
    per, eps, desc = rows(S, ms, full, feats)
    out["imag"] = round(boot(eps, per[:, 0])["value"], 2)
    out["null_minus_imag_by_feature(pool=all others)"] = {f: fmt(boot(eps, per[:, i + 1] - per[:, 0]))
                                                          for i, f in enumerate(feats)}
    # descriptors: clean vs other chunks (sim frame)
    for k, d in desc.items():
        out[f"{k}_chunks"] = {"n": len(d), "stationary_ade(motion)": round(float(d[:, 0].mean()), 2),
                              "nearest_ade": round(float(d[:, 1].mean()), 2),
                              "nearest_state_dist_m": round(float(np.median(d[:, 2])), 3),
                              "imag_ade_simtruth": round(float(d[:, 3].mean()), 2)}
    # pool of ONE other episode (as CONF1): average over every single-episode pool choice per episode
    one = []
    for e in S:
        if len(full[e.stem]) < 2:
            continue
    choices = {e.stem: full[e.stem] for e in S}
    # enumerate one-episode pools: for each episode, each other same-task episode
    vals, eps1 = [], None
    import itertools
    combos = list(itertools.product(*[range(len(choices[e.stem])) for e in S]))
    rng = np.random.default_rng(0)
    pick = [combos[i] for i in rng.choice(len(combos), size=min(16, len(combos)), replace=False)]
    diffs, nulls = [], []
    for cb in pick:
        pools = {e.stem: [choices[e.stem][i]] for e, i in zip(S, cb)}
        p1, e1, _ = rows(S, ms, pools, feats[:1])
        b = boot(e1, p1[:, 1] - p1[:, 0])
        diffs.append((b["value"], b["ci"][0], b["ci"][1])); nulls.append(boot(e1, p1[:, 1])["value"])
    diffs = np.asarray(diffs)
    out["pool_one_episode(frozen features), over 16 pool draws"] = {
        "nearest_ade_mean": round(float(np.mean(nulls)), 2),
        "diff_mean": round(float(diffs[:, 0].mean()), 2), "diff_range": [round(float(diffs[:, 0].min()), 2),
                                                                       round(float(diffs[:, 0].max()), 2)],
        "ci_lo_min": round(float(diffs[:, 1].min()), 2)}
    out["pool_all_others nearest_ade"] = round(boot(eps, per[:, 1])["value"], 2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
