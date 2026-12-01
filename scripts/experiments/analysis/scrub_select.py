"""CS1 donor selection (causal scrubbing, 2026-11-25): for every first forecast (t = 0) of R1 (starts 0-9) and B (starts
10-19), pick a donor first forecast from ANOTHER task whose imagined arm path (probe readout, +4..+32) is nearest to the
recipient's own imagined path, and a random other-task donor. The GPU stage swaps each donor's future K/V into the
recipient: if the arm path were all the action expert reads, the path-matched swap would barely change the actions.

    python scrub_select.py <out json> <unused> <mode: other | same> <run R1> <run B>
mode "other": donors from other tasks (CS1); "same": donors from the same task, other starts (CS1b, closer paths).
Writes {recipient obs id: {"matched": donor obs id, "matched_cm": path distance, "random": donor obs id,
"random_cm": ...}} with obs ids "libero_goal-t<task>-s<start>" (start = trial index, runner.py:100-101).
"""
import json
import sys
from pathlib import Path

import numpy as np

import wam_interp.experiments.traj as T

LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def first_forecasts(run, first_start):
    eps = T.load_episodes(run)
    r = T.analyze(eps, n_folds=5, lams_rel=LAMS)
    out = {}
    for i in np.flatnonzero(r["t"] == 0):
        e = r["episodes"][r["ep"][i]]                                  # "libero_goal-t3/ep007"
        task, k = e.split("/")
        out[f"{task}-s{first_start + int(k[2:])}"] = 100 * r["img"][i]  # [8, 3] cm, displacement from start
    return out


def main():
    out, mode = Path(sys.argv[1]), Path(sys.argv[3]).name          # replan_cpu.sbatch prefixes args with a path
    if mode not in ("other", "same"):
        raise SystemExit(f"mode must be other or same, got {mode}")
    paths = first_forecasts(Path(sys.argv[4]), 0) | first_forecasts(Path(sys.argv[5]), 10)
    ids = sorted(paths)
    task = {i: i.rsplit("-s", 1)[0] for i in ids}
    rng = np.random.default_rng(0)
    R = {}
    for rec in ids:
        cands = [d for d in ids if d != rec and (task[d] == task[rec]) == (mode == "same")]
        dist = np.array([np.linalg.norm(paths[rec] - paths[d], axis=1).mean() for d in cands])
        j, k = int(np.argmin(dist)), int(rng.integers(len(cands)))
        R[rec] = {"matched": cands[j], "matched_cm": float(dist[j]), "random": cands[k], "random_cm": float(dist[k]),
                  "median_cm": float(np.median(dist))}
    out.write_text(json.dumps(R, indent=1))
    m, rd = np.array([v["matched_cm"] for v in R.values()]), np.array([v["random_cm"] for v in R.values()])
    print(f"{len(R)} recipients; matched path distance {m.mean():.2f} cm (median {np.median(m):.2f}), random "
          f"{rd.mean():.2f} cm; matched < 1 cm for {(m < 1).sum()}")


if __name__ == "__main__":
    main()
