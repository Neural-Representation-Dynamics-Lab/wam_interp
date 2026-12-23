"""MECH0 (tasks/corr2.md): what happens at each gripper close in CL2/CL3/CL3R closed-loop rollouts.

A close is a step where the gripper command turns from open (< 0) to closed (> 0). Its outcome is the finger gap
(qpos 8 - qpos 9 of the saved state) HOLD steps later, or on the last step before the next open command if that
comes first: a gap under MISS_GAP means the fingers met on nothing (a missed grasp).

    python scripts/cl_grasp.py ARM=run_dir[,run_dir...] ...
"""

import json
import sys
from pathlib import Path

import numpy as np

WARMUP, CHUNK = 30, 32  # E7 protocol: warm-up steps before the first call, actions per chunk at replan 32
HOLD, MISS_GAP = 15, 0.01  # steps after a close to read the gap; m (open ~0.08, a held can 0.02-0.06, empty ~0.002)


def closes(actions, states):
    """[(step, chunk position, gap, reopened within HOLD)] for each close command after the warm-up."""
    grip = actions[:, 6]  # [T]
    gap = states[:, 8] - states[:, 9]  # [T + 1]; state t is before action t
    out = []
    for t in range(WARMUP + 1, len(grip)):
        if grip[t - 1] < 0 < grip[t]:
            opens = np.flatnonzero(grip[t:] < 0)
            end = min(t + HOLD, t + opens[0] if len(opens) else len(grip), len(grip))
            out.append((t, (t - WARMUP) % CHUNK, float(gap[end]), bool(end < t + HOLD)))
    return out


def episodes(run_dir):
    """(task, state, success, actions, states) per trial of a run."""
    report, = Path(run_dir).glob("libero_10_original*.json")
    report = json.loads(report.read_text())
    seed = report["config"]["seed"]
    for trial in report["trials"]:
        z = np.load(Path(run_dir) / "rollouts" / f"seed{seed}_{trial['task_id']}_{trial['trial_index']}.npz")
        yield trial["task_id"], trial["initial_state_index"], trial["success"], z["actions"], z["states"]


def summary(runs):
    rows = [(ok, c) for run in runs for _, _, ok, a, s in episodes(run) for c in closes(a, s)]
    n_ep = sum(1 for run in runs for _ in episodes(run))
    out = {"episodes": n_ep, "closes": len(rows), "closes_per_episode": len(rows) / n_ep}
    for name, sel in (("all", rows), ("success", [r for r in rows if r[0]]), ("failure", [r for r in rows if not r[0]])):
        c = [r[1] for r in sel]
        miss = [x for x in c if x[2] < MISS_GAP]
        out[name] = {"closes": len(c), "miss": len(miss), "reopened_early": sum(int(x[3]) for x in c),
                     "first_half": sum(int(x[1] < CHUNK // 2) for x in c),
                     "miss_first_half": sum(int(x[1] < CHUNK // 2) for x in miss)}
    return out


if __name__ == "__main__":
    arms = dict(arg.split("=") for arg in sys.argv[1:])
    print(json.dumps({arm: summary(dirs.split(",")) for arm, dirs in arms.items()}, indent=1))
