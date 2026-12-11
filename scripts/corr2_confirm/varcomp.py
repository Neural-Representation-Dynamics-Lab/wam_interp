"""Who moves the hand: the sampled video or the action sampler? Per branched state, the executed endpoint
(projected sim EEF at the last frame, px) is a V x A crossed table (video seed x action seed). Two-way random-effects
decomposition without replication, sums of squares pooled over states per episode:
  sd_video  = sqrt((MS_v - MS_r) / A)   spread from the video seed
  sd_action = sqrt((MS_a - MS_r) / V)   spread from the action seed
  sd_resid  = sqrt(MS_r)                interaction + run-to-run noise
Imagined frames do not depend on the action seed (checked: byte-identical), so sd_action is motion the video does
not show.

  python varcomp.py EPISODES_DIR        -> json on stdout
  python varcomp.py --test              -> planted known-answer cases
"""
import json
import sys
from pathlib import Path

import numpy as np
from einops import reduce
from scipy import stats as ss


def table(ep, c):
    """[V, A, 2] executed endpoints of one branched state, rows = video seeds, columns = action seeds."""
    from corr2 import traj
    from corr2.load import project
    bs = traj.states(ep)[c]
    vs, as_ = np.unique(ep.br_vseed[bs]), np.unique(ep.br_aseed[bs])
    if len(bs) != len(vs) * len(as_):
        raise ValueError(f"{ep.stem} chunk {c}: branches are not a full video x action crossing")
    xy = project(ep.br_eef[bs, -1], ep.cam)  # [n_b, 2]
    out = np.empty((len(vs), len(as_), 2))
    for b, p in zip(bs, xy):
        out[np.searchsorted(vs, ep.br_vseed[b]), np.searchsorted(as_, ep.br_aseed[b])] = p
    return out


def ss_parts(t):
    """t [V, A, 2] -> (SS_v, SS_a, SS_r) summed over x and y."""
    V, A, _ = t.shape
    m = reduce(t, "v a xy -> xy", "mean")
    rv = reduce(t, "v a xy -> v xy", "mean") - m
    ca = reduce(t, "v a xy -> a xy", "mean") - m
    r = t - m - rv[:, None] - ca[None]
    return np.array([A * (rv ** 2).sum(), V * (ca ** 2).sum(), (r ** 2).sum()])


def components(S_, n, V, A):
    """Pooled SS [3] over n tables (2 coordinates each) -> variance components (px^2, per coordinate)."""
    dof = 2 * n * np.array([V - 1, A - 1, (V - 1) * (A - 1)])
    ms_v, ms_a, ms_r = S_ / dof
    return np.array([(ms_v - ms_r) / A, (ms_a - ms_r) / V, ms_r])


def t_int(v):
    v = np.asarray(v, float)
    m, s = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    h = ss.t.ppf(.975, len(v) - 1) * s
    return {"value": float(m), "ci": [float(m - h), float(m + h)], "n": len(v)}


def summarize(per):
    """per: list of (SS [3], n_tables, V, A) per episode -> pooled components + episode t-intervals."""
    V, A = per[0][2], per[0][3]
    tot = components(sum(p[0] for p in per), sum(p[1] for p in per), V, A)
    eps = np.array([components(p[0], p[1], V, A) for p in per])  # [n_eps, 3]
    share = eps[:, 0] / eps.sum(1)
    return {"V": int(V), "A": int(A), "n_states": int(sum(p[1] for p in per)), "n_episodes": len(per),
            "pooled_sd_px": dict(zip(("video", "action", "resid"), np.sqrt(np.clip(tot, 0, None)).tolist())),
            "pooled_share_video": float(tot[0] / tot.sum()), "pooled_share_action": float(tot[1] / tot.sum()),
            "var_video_minus_action_px2": t_int(eps[:, 0] - eps[:, 1]), "share_video": t_int(share)}


def main(ep_dir):
    from corr2 import traj
    from corr2.load import episode
    per = []
    for f in sorted(Path(ep_dir).glob("*.npz")):
        e = episode(f)
        if not len(e.br_c):
            continue
        ts = [table(e, c) for c in traj.states(e)]
        per.append((sum(ss_parts(t) for t in ts), len(ts), ts[0].shape[0], ts[0].shape[1]))
    print(json.dumps({"model": e.meta["model"]} | summarize(per), indent=1))


def test():
    rng = np.random.default_rng(0)
    V, A = 4, 2
    for sv, sa, sr in ((1.0, 0.0, 0.2), (0.0, 1.0, 0.2), (0.5, 0.5, 0.2), (0.0, 0.0, 0.5)):
        per = []
        for _ in range(20):  # episodes
            ts = [rng.normal(0, sv, (V, 1, 2)) + rng.normal(0, sa, (1, A, 2)) + rng.normal(0, sr, (V, A, 2)) + 50
                  for _ in range(12)]
            per.append((sum(ss_parts(t) for t in ts), len(ts), V, A))
        r = summarize(per)
        got = r["pooled_sd_px"]
        print(f"planted sd v/a/r {sv}/{sa}/{sr} -> {got['video']:.2f}/{got['action']:.2f}/{got['resid']:.2f}, "
              f"v-a {r['var_video_minus_action_px2']['value']:+.3f} {[round(x, 3) for x in r['var_video_minus_action_px2']['ci']]}")
        assert abs(got["video"] - sv) < .15 and abs(got["action"] - sa) < .25 and abs(got["resid"] - sr) < .05


if __name__ == "__main__":
    test() if sys.argv[1] == "--test" else main(sys.argv[1])
