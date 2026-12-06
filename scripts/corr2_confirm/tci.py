"""Pilot C1 (frozen and velocity null) and C2 with a cluster t-interval (df = n_eps - 1) instead of the bootstrap."""
import sys
from pathlib import Path
import numpy as np
from scipy import stats as ss
import posthoc as P
from corr2.load import episode
from corr2.run import load_measures
sys.argv = sys.argv  # EP_DIR MEAS_DIR
S = []
for f in sorted(Path(sys.argv[1]).glob("*.npz")):
    e = episode(f); e.meta["_path"] = str(f); S.append(e)
ms = {e.stem: load_measures(Path(sys.argv[2]) / f"{e.stem}.npz", e) for e in S}
sys.path.insert(0, str(Path(__file__).parent))
import c1_checks as C
per, eps, _ = C.rows(S, ms, {e.stem: [o for o in S if o.task == e.task and o.stem != e.stem] for e in S},
                     ["frozen(eef+grip+obj)", "frozen+vel4x4"])
t = lambda v: (lambda m, s, n: f"{m:+.2f} [{m - ss.t.ppf(.975, n - 1) * s:+.2f}, {m + ss.t.ppf(.975, n - 1) * s:+.2f}]")(np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v)), len(v))
c2 = [P.own_plan_image(e)[:, 0].mean() for e in S if len(e.br_c)]
print(S[0].meta["model"], "C1 frozen", t(per[:, 1] - per[:, 0]), "| C1 vel null", t(per[:, 2] - per[:, 0]), "| C2", t(c2))
