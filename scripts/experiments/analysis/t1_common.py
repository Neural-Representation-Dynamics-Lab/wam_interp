"""T1c (2026-11-25, POST HOC after T1's check failed: the t = 0 forecast, one identical latent in every run, reads
up to 4.6 cm apart because each run's compaction fits its own probe). The latents were not kept, so: one common
forecast = the mean of the five runs' readouts of that latent; compare it with each run's executed path. A lead.

    python t1_common.py <out json> <n_boot> <unused> <run k4> <run k8> <run k16> <run k24> <run k32>

Reports: probe disagreement (mean / max |readout_k - common|); executed-path identity at h = 4 (all k execute the same
first 4 steps); err_k(h) = |common(+h) - executed_k(+h)| cm; err32(k = 4) - err32(k = 32) with the T1 bootstrap
(episodes within task); probe-free divergence of the executed paths |executed_4(+h) - executed_32(+h)| cm.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("t1_analysis", Path(__file__).with_name("t1_analysis.py"))
t1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t1)

out, nb = Path(sys.argv[1]), int(sys.argv[2])
runs = [Path(p) for p in sys.argv[4:]]
ks = [int(re.search(r"t1-k(\d+)", r.name).group(1)) for r in runs]
data = {k: t1.first_forecasts(r) for k, r in zip(ks, runs)}
offs = data[ks[0]][1]
ids = sorted(set.intersection(*(set(d[0]) for d in data.values())))
img = np.stack([[data[k][0][i]["img"] for i in ids] for k in ks])          # [K, E, H, 3] cm
act = {k: np.array([data[k][0][i]["act"] for i in ids]) for k in ks}       # [E, H, 3]
common = img.mean(0)
dis = np.linalg.norm(img - common, axis=-1)                                 # [K, E, H]
h4, h32 = offs.index(4), offs.index(32)
same4 = max(float(np.abs(act[k][:, h4] - act[ks[0]][:, h4]).max()) for k in ks)
err = {k: np.linalg.norm(common - act[k], axis=-1) for k in ks}            # [E, H]
task = np.array([data[ks[0]][0][i]["task"] for i in ids])
pools = [np.flatnonzero(task == q) for q in np.unique(task)]
rng = np.random.default_rng(0)


def ci(v):
    reps = [v[np.concatenate([rng.choice(p, len(p)) for p in pools])].mean(0) for _ in range(nb)]
    return np.quantile(reps, [0.025, 0.975], axis=0).tolist()


d = err[min(ks)][:, h32] - err[max(ks)][:, h32]
div = np.linalg.norm(act[min(ks)] - act[max(ks)], axis=-1)                 # [E, H]
R = {"episodes": len(ids), "offs": offs,
     "probe_disagreement_cm": {"mean": float(dis.mean()), "max": float(dis.max()),
                               "by_k_mean": {f"k{k}": float(dis[j].mean()) for j, k in enumerate(ks)}},
     "executed_identical_at_h4_max_diff_cm": same4,
     "err_common_cm_by_h": {f"k{k}": err[k].mean(0).tolist() for k in ks},
     "err32_k4_minus_k32": {"est": float(d.mean()), "ci95": ci(d)},
     "executed_divergence_k4_vs_k32_cm_by_h": {"mean": div.mean(0).tolist(), "ci95": ci(div)}}
out.write_text(json.dumps(R, indent=1))
print(json.dumps({k: R[k] for k in ("episodes", "probe_disagreement_cm", "executed_identical_at_h4_max_diff_cm",
                                    "err32_k4_minus_k32")}, indent=1))
for k in ks:
    print(f"k{k} err(common) by h", np.round(err[k].mean(0), 2))
print("executed divergence k4 vs k32 by h", np.round(div.mean(0), 2))
