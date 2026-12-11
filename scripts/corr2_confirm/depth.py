"""DEPTH1 read: after k of Faster-WAM's own video denoising steps, does the sampled video decide more of where the
hand goes? Per episode, d = var_video - var_action of the executed branch endpoints (varcomp.py's decomposition,
px^2 at the model's 224 px). Primary: mean over episodes of d[k] - d[0], paired by (task, init), 95% t-interval.

  python depth.py K0_EPISODES_DIR K_EPISODES_DIR   -> json on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

import varcomp as V


def per_episode(ep_dir):
    """{(task, init): [var_video, var_action, var_resid]} (px^2), every episode branched."""
    from corr2 import traj
    from corr2.load import episode

    out = {}
    for f in sorted(Path(ep_dir).glob("*.npz")):
        e = episode(f)
        ts = [V.table(e, c) for c in traj.states(e)]
        out[e.meta["task_id"], e.meta["init_id"]] = V.components(sum(V.ss_parts(t) for t in ts), len(ts),
                                                                 *ts[0].shape[:2])
    return out


def main(base, deep):
    a, b = per_episode(base), per_episode(deep)
    if a.keys() != b.keys():
        raise ValueError(f"Episodes differ between the runs: {sorted(a.keys() ^ b.keys())}")
    keys = sorted(a)
    d = lambda x: np.array([x[k][0] - x[k][1] for k in keys])  # [n_eps]
    share = lambda x: np.array([x[k][0] / x[k].sum() for k in keys])
    print(json.dumps({"episodes": len(keys), "d_k0_px2": V.t_int(d(a)), "d_k_px2": V.t_int(d(b)),
                      "primary_dk_minus_d0_px2": V.t_int(d(b) - d(a)),
                      "share_video_k_minus_0": V.t_int(share(b) - share(a))}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
