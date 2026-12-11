"""MISS1c (pre-registered 2026-11-25 after MISS1b's label failed its diagnostic; a new test with a new label; known
before freezing: the label diagnostic's lift counts per task, not any AUC with this label): does the imagined future
foresee whether a grasp attempt LIFTS the object or fails?

    python miss1c.py <out json> <n_boot> <unused> <replay dir> <run dir> [<run dir> ...]   (the run with cx0 is OOD)

MISS1b's HOLD (_check_grasp 12 steps after the close) missed real holds (task 1: 6 of 10 bowls that rise 14 cm
labelled air) and its 8 cm 3-D nearness excluded wine-bottle grasps (origin at the base, median 11.5 cm away).
Here: only LIBERO-Goal tasks 1 2 4 6 8 9 (every close is a grasp attempt; drawer, stove and push tasks are out).
Event object = the movable object nearest the EEF in xy at the close; closes farther than NEAR_XY = 6 cm in xy from
every movable object are excluded and counted. HOLD = that object rises >= LIFT (2 cm) within LIFT_WIN (40) steps;
AIR otherwise (a failed or slipped grasp). Everything else (rows, scores, gates M0 / M1, PRIMARY, 2 x 2) is miss1b.py
unchanged (frozen 25a277151e0cbcdc).
"""
import numpy as np

import goal_corr as G
import miss1b as M

TASKS = {f"libero_goal-t{k}" for k in (1, 2, 4, 6, 8, 9)}
NEAR_XY = 0.06


def closes(e, rep):
    if e["task"] not in TASKS:
        return []
    close, _ = G.events(G.executed_gripper(e))
    out = []
    for c in close:
        if c + M.LIFT_WIN >= len(rep["obj"]):
            continue
        d = np.linalg.norm(rep["obj"][c, :, :2] - e["eef"][c][None, :2], axis=1)
        k = int(np.argmin(d))
        if d[k] > NEAR_XY:
            out.append((int(c), None, None))
            continue
        z = rep["obj"][c:c + M.LIFT_WIN + 1, k, 2]
        lifted = bool(z.max() - z[0] >= M.LIFT)
        out.append((int(c), lifted, lifted))
    return out


M.closes = closes      # miss1b.rows_of and miss1b.main look closes up at call time

if __name__ == "__main__":
    M.main()
