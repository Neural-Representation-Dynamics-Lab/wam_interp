"""CONF1 reading (ii)-(iii) (corr2.md, pre-stated 02:29): episode-level cluster t-intervals, the motion-history
nearest-state null, and C2's normalized effect and median. Reuses the frozen red-team functions unchanged.

  python sens.py EPISODES_DIR MEASURES_DIR -> json on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as ss

sys.path.insert(0, "/private/tmp/claude-501/s/643631729504/scratchpad/redteam")
import c1_checks as C  # noqa: E402
import posthoc as P  # noqa: E402
from corr2 import stats  # noqa: E402
from corr2.load import episode  # noqa: E402
from corr2.run import load_measures  # noqa: E402


def t_int(v):
    v = np.asarray(v, float)
    m, s = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    h = ss.t.ppf(.975, len(v) - 1) * s
    return {"value": float(m), "ci": [float(m - h), float(m + h)], "n": len(v), "ci_type": "t, episodes, df n-1"}


def main(ep_dir, m_dir):
    S = []
    for f in sorted(Path(ep_dir).glob("*.npz")):
        e = episode(f)
        e.meta["_path"] = str(f)
        S.append(e)
    ms = {e.stem: load_measures(Path(m_dir) / f"{e.stem}.npz", e) for e in S}
    pools = {e.stem: [o for o in S if o.task == e.task and o.stem != e.stem] for e in S}
    per, eps, _ = C.rows(S, ms, pools, ["frozen(eef+grip+obj)", "frozen+vel4x4"])
    cl, st = [e.cluster for e in eps], [e.task for e in eps]
    out = {"model": S[0].meta["model"], "n_eps_c1": len(eps),
           "c1_frozen_t": t_int(per[:, 1] - per[:, 0]),
           "c1_vel_boot": stats.boot(per[:, 2] - per[:, 0], cl, st), "c1_vel_t": t_int(per[:, 2] - per[:, 0]),
           "vel_null_ade": t_int(per[:, 2])}
    br = [e for e in S if len(e.br_c)]
    if br:
        u = [P.own_plan_image(e) for e in br]
        allu = np.concatenate(u)
        out |= {"c2_t": t_int([x[:, 0].mean() for x in u]), "c2_median_unit": float(np.median(allu[:, 0])),
                "c2_normalized": float(allu[:, 0].mean() / allu[:, 1].mean())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
