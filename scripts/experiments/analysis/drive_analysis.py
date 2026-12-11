"""O1b (rule written in tasks/experiments.md before data, 2026-11-25): in closed loop, does the robot carry out an
untrained motion when every replan's imagined future is a render of that motion from the current state?

    python drive_analysis.py <out json> <n_boot> <unused> <sweep out dir>

drive/<scene>.npz holds end-effector paths (replans x prefix steps + 1, metres) for "native" and each scripted
direction d (unit vector). progress_k = (eef[k] - eef[0]) . d in cm.
PRIMARY per direction: mean over scenes of progress_drive(end) - progress_native(end), 95% CI by bootstrap over scenes:
> 0 -> the robot moves along the untrained direction in closed loop. Descriptive: progress after each replan (does it
keep going or fall back to the task), and the mean per-step speed along d in the last replan vs the first.
"""
import json
import sys
from pathlib import Path

import numpy as np

DIRS = {"pz": (0, 0, 1), "py": (0, 1, 0), "nx": (-1, 0, 0)}


def analyze(scenes, prefix, nb):
    R = {"scenes": len(scenes)}
    rng = np.random.default_rng(0)
    for name, d in DIRS.items():
        d = np.asarray(d, float) / np.linalg.norm(d)
        prog = np.stack([100 * (s[name] - s[name][0]) @ d for s in scenes])         # [S, T]
        nat = np.stack([100 * (s["native"] - s["native"][0]) @ d for s in scenes])
        diff = prog[:, -1] - nat[:, -1]
        reps = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(nb)]
        marks = list(range(prefix, prog.shape[1], prefix))
        R[name] = {"end_diff_cm": {"est": float(diff.mean()), "ci95": np.quantile(reps, [0.025, 0.975]).tolist()},
                   "drive_progress_cm_by_replan": prog[:, marks].mean(0).tolist(),
                   "native_progress_cm_by_replan": nat[:, marks].mean(0).tolist(),
                   "call": "moves along the untrained direction" if np.quantile(reps, 0.025) > 0 else "no evidence"}
    return R


def selftest():
    rng = np.random.default_rng(0)
    scenes = []
    for _ in range(20):
        t = np.arange(49)[:, None]
        s = {"native": np.cumsum(rng.normal(0, 0.001, (49, 3)), 0)}
        for name, d in DIRS.items():
            s[name] = s["native"] + 0.004 * t * np.asarray(d, float) / np.linalg.norm(d)
        scenes.append(s)
    R = analyze(scenes, 8, 200)
    assert all(R[n]["call"] == "moves along the untrained direction" and abs(R[n]["end_diff_cm"]["est"] - 19.2) < 0.5
               for n in DIRS), R
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    scenes = []
    for f in sorted(Path(run, "drive").glob("*.npz")):
        with np.load(f) as z:
            scenes.append({k.split("__")[0]: z[k] for k in z.files})
    cfg = json.loads(Path(run, "run_config.json").read_text())
    prefix = int(cfg.get("args", cfg).get("prefix_steps", 8))
    R = analyze(scenes, prefix, nb)
    out.write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
