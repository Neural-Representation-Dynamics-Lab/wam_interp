"""CORR2 out-of-distribution reads (corr2.md "Pre-registrations 2026-12-06 ~09:25" and its amendment, before any OOD
data). C1 as posthoc.c1 (clean chunks, TAU, SESOI, cluster bootstrap) with the nearest-state lookup pool set by a rule:
  all      every other episode of the base task (posthoc.c1's pool)
  other    every other episode of the base task outside the episode's cluster (OOD: variant, ID: task x init), so a
           run from the same start (another seed of the same variant) is never the lookup. The OOD primary.
  partner  one episode: the first, by stem, of the next cluster of the base task in sorted cluster order (cyclic).
           One-run pools in ID and OOD alike, so OOD - ID compares like with like.
OOD - ID: mean per-episode (lookup minus imagined ADE, clean chunks) under "partner", OOD set minus ID set; clusters
resampled within task strata, independently per set; 95% percentile interval. Descriptive (secondary).

  python ood.py OOD_EPISODES OOD_MEASURES ID_EPISODES ID_MEASURES -> json on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

from corr2 import stats, traj
from corr2.load import episode, grid
from corr2.run import load_measures

import posthoc as P


def pools(S, rule):
    """{stem: [lookup episodes]} under the rule."""
    out = {}
    for e in S:
        task = [o for o in S if o.task == e.task and o.stem != e.stem]
        if rule == "all":
            out[e.stem] = task
        elif rule == "other":
            out[e.stem] = [o for o in task if o.cluster != e.cluster]
        elif rule == "partner":
            cl = sorted({o.cluster for o in S if o.task == e.task})
            nxt = cl[(cl.index(e.cluster) + 1) % len(cl)]
            out[e.stem] = sorted((o for o in task if o.cluster == nxt), key=lambda o: o.stem)[:1]
        else:
            raise ValueError(f"unknown pool rule {rule}")
    return out


def per_episode(S, ms, pool):
    """Episodes with a clean chunk and their [n, 1 + n_nulls] mean ADE (imagined, then each null), as posthoc.c1."""
    per, eps, dropped, n_clean, n_all = [], [], [], 0, 0
    for e in S:
        rows = []
        for c in range(1, len(e.t0)):
            ts, truth, preds, _ = traj.predictions(e, ms[e.stem], pool[e.stem], c)
            n_all += 1
            if np.linalg.norm(ms[e.stem]["tr_real"][c, grid(e)[c], 0] - truth, axis=1).max() <= P.TAU:
                rows.append([traj.ade(ts, preds[k], truth)[0] for k in ("imag", *traj.NULLS)])
        if rows:
            per.append(np.mean(rows, 0)); eps.append(e); n_clean += len(rows)
        else:
            dropped.append(e.stem)
    return eps, np.asarray(per), {"dropped_no_clean_chunk": dropped, "n_clean_chunks": n_clean, "n_chunks": n_all}


def c1(S, ms, rule):
    eps, per, counts = per_episode(S, ms, pools(S, rule))
    out = {"pool": rule, "tau_px": P.TAU, "sesoi_px": P.SESOI, "n_episodes": len(eps), **counts,
           "imag": P.boot(eps, per[:, 0])}
    for i, k in enumerate(traj.NULLS, 1):
        d = P.boot(eps, per[:, i] - per[:, 0])
        lo, hi = d["ci"]
        out[k] = P.boot(eps, per[:, i])
        out[f"{k}_minus_imag"] = d | {"verdict": "beyond" if lo > 0 and d["value"] >= P.SESOI
                                      else "absent" if -P.SESOI < lo and hi < P.SESOI else "inconclusive"}
    return out


def mean_draws(eps, vals, rng):
    """[REPS] bootstrap means of per-episode vals, clusters resampled within task strata (stats._draws, own rng)."""
    means, st = stats._clusters(stats._check(vals), [e.cluster for e in eps], [e.task for e in eps], np.mean)
    out = np.zeros(stats.REPS)
    for s in sorted(set(st)):
        m = means[st == s]
        out += m[rng.integers(len(m), size=(stats.REPS, len(m)))].sum(1)
    return float(means.mean()), out / len(means)


def ood_minus_id(ood, ood_ms, id_, id_ms):
    """Partner-pool (nearest minus imagined) per episode, OOD mean minus ID mean, in px."""
    rng = np.random.default_rng(stats.SEED)
    i = 1 + traj.NULLS.index("nearest")
    res = {}
    for name, S, ms in (("ood", ood, ood_ms), ("id", id_, id_ms)):
        eps, per, _ = per_episode(S, ms, pools(S, "partner"))
        res[name] = mean_draws(eps, per[:, i] - per[:, 0], rng)
    d = res["ood"][1] - res["id"][1]
    return {"ood_px": res["ood"][0], "id_px": res["id"][0], "value": res["ood"][0] - res["id"][0],
            "ci": np.quantile(d, [.025, .975]).tolist(), "ci_type": stats.CI + ", each set independently"}


def factors(S, ms):
    """Per OOD factor: success count and (nearest minus imagined) under the "other" pool, descriptive."""
    eps, per, _ = per_episode(S, ms, pools(S, "other"))
    i = 1 + traj.NULLS.index("nearest")
    out = {}
    for f in sorted({e.factor for e in S}):
        idx = [j for j, e in enumerate(eps) if e.factor == f]
        sub = [e for e in S if e.factor == f]
        out[f] = {"episodes": len(sub), "success": sum(e.success for e in sub),
                  "nearest_minus_imag": stats.describe(per[idx, i] - per[idx, 0], [eps[j].cluster for j in idx],
                                                       [eps[j].task for j in idx]) if idx else None}
    return out


def load(ep_dir, m_dir):
    S = [episode(f) for f in sorted(Path(ep_dir).glob("*.npz"))]
    return S, {e.stem: load_measures(Path(m_dir) / f"{e.stem}.npz", e) for e in S}


def main(ood_ep, ood_m, id_ep, id_m):
    ood, ood_ms = load(ood_ep, ood_m)
    id_, id_ms = load(id_ep, id_m)
    if not all(e.ood for e in ood) or any(e.ood for e in id_):
        raise ValueError("the first set must be all OOD and the second all ID")
    print(json.dumps({"model": ood[0].meta["model"], "n_ood": len(ood), "success_ood": sum(e.success for e in ood),
                      "c1_other": c1(ood, ood_ms, "other"), "ood_minus_id": ood_minus_id(ood, ood_ms, id_, id_ms),
                      "by_factor": factors(ood, ood_ms)}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
