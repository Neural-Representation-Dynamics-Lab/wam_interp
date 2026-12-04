"""T1 (rule in tasks/experiments.md, written before data, 2026-11-25): how much of the FIRST imagined future does the
robot end up executing, as a function of the replan interval k?

    python t1_analysis.py <out json> <n_boot> <unused> <run k4> <run k8> <run k16> <run k24> <run k32>

Reads each run's compact readouts.npz (traj.analyze output). The t = 0 forecast is the same imagined future in every
run (same observation and seed); checked below. err_k(h) = |imagined(+h) - executed_k(+h)| in cm, per episode.
PRIMARY: mean err at h = 32 for k = 4 minus k = 32, paired over episodes, 95% CI by bootstrap over episodes within
task. Descriptive: err and departure correlation for every h x k, and over all chunks of each run.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np


def first_forecasts(run):
    z = np.load(Path(run, "readouts.npz"), allow_pickle=False)
    eps, t, ep = z["episodes"], z["t"], z["ep"]
    out = {}
    for i in np.flatnonzero(t == 0):
        out[str(eps[ep[i]])] = {"img": 100 * z["img"][i], "act": 100 * z["act"][i], "task": int(z["task"][i])}
    allc = {"img": 100 * z["img"], "act": 100 * z["act"], "task": z["task"], "t": t, "fold": z["fold"]}
    return out, [int(o) for o in z["offs"]], allc


def main():
    out, nb = Path(sys.argv[1]), int(sys.argv[2])
    runs = [Path(p) for p in sys.argv[4:]]
    ks = [int(re.search(r"t1-k(\d+)", r.name).group(1)) for r in runs]
    data = {k: first_forecasts(r) for k, r in zip(ks, runs)}
    offs = data[ks[0]][1]
    ids = sorted(set.intersection(*(set(d[0]) for d in data.values())))
    same = max(float(np.abs(data[k][0][i]["img"] - data[ks[0]][0][i]["img"]).max()) for k in ks for i in ids)
    R = {"episodes": len(ids), "first_forecast_max_diff_cm_across_runs": same, "offs": offs, "k": ks, "table": {}}
    err = {k: np.array([np.linalg.norm(data[k][0][i]["img"] - data[k][0][i]["act"], axis=-1) for i in ids]) for k in ks}
    for k in ks:
        R["table"][f"k{k}"] = {"err_cm_by_h": err[k].mean(0).tolist()}
    task = np.array([data[ks[0]][0][i]["task"] for i in ids])
    h = offs.index(32)
    d = err[min(ks)][:, h] - err[max(ks)][:, h]
    rng = np.random.default_rng(0)
    pools = [np.flatnonzero(task == q) for q in np.unique(task)]
    reps = [d[np.concatenate([rng.choice(p, len(p)) for p in pools])].mean() for _ in range(nb)]
    R["primary_err32_k_min_minus_k_max"] = {"est": float(d.mean()), "ci95": np.quantile(reps, [0.025, 0.975]).tolist(),
                                             "k_min": min(ks), "k_max": max(ks)}
    for k in ks:                                                         # all chunks (population differs by k)
        a = data[k][2]
        R["table"][f"k{k}"]["all_chunks_err_cm_by_h"] = np.linalg.norm(a["img"] - a["act"], axis=-1).mean(0).tolist()
        R["table"][f"k{k}"]["all_chunks"] = int(len(a["t"]))
    out.write_text(json.dumps(R, indent=2))
    print(json.dumps({k: v for k, v in R.items() if k != "table"}, indent=1))
    for k in ks:
        print(f"k{k}", "t0 err by h", np.round(R["table"][f"k{k}"]["err_cm_by_h"], 2), "| all chunks",
              np.round(R["table"][f"k{k}"]["all_chunks_err_cm_by_h"], 2))


if __name__ == "__main__":
    main()
