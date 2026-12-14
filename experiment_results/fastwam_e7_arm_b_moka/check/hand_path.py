"""Where the hand goes in chosen moka pot episodes (after the runs, not a protocol measure).

usage: hand_path.py <seed:variant> ...

For both arms of each episode, from its saved states: the distance from the gripper site to the script's grip
point on moka_pot_1 (handle root, e7_pick_place.HANDLE_GRIP) every 50 steps, its minimum and when, the gripper
opening there, and the pot's height above its start at the end. Also every 50 steps: how far the site is above
the grip point and how far aside, the gripper opening and the pot's tilt from upright; and the height above the
grip point at which the script carries the hand over the pot. Writes check/hand_path.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

from e7_pick_place import CLEARANCE, FINGERTIP, HANDLE_GRIP, PickPlace, scripted_goal
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark

HERE = Path(__file__).resolve().parents[1]


def path(suite, arm, seed, variant):
    task = suite.get_task(variant)
    env = create_libero_environment(task, 128, _episode_seed(seed, variant, 0))
    env.seed(_episode_seed(seed, variant, 0))
    env.reset()
    script = PickPlace(env, scripted_goal(env, task.name, False))
    data, site = script.data, script.robot.eef_site_id
    states = np.load(HERE / "runs" / arm / "ood" / arm / "rollouts" / f"seed{seed}_{variant}_0.npz")["states"]
    distances, openings, above, aside, tilt, start, travel = [], [], [], [], [], None, None
    for state in states:
        env.env.sim.set_state_from_flattened(state)
        env.env.sim.forward()
        position, frame = (np.array(x) for x in script.pose(script.obj))
        start = position if start is None else start
        grip = position + frame @ HANDLE_GRIP["moka_pot"]
        if travel is None:
            travel = float(script.corners(script.obj)[:, 2].max() + CLEARANCE + FINGERTIP - grip[2])
        offset = data.site_xpos[site] - grip
        distances.append(float(np.linalg.norm(offset)))
        above.append(float(offset[2]))
        aside.append(float(np.linalg.norm(offset[:2])))
        tilt.append(float(np.degrees(np.arccos(np.clip(frame[2, 2], -1.0, 1.0)))))
        openings.append(float(script.opening()))
    env.close()
    low = int(np.argmin(distances))
    cm = lambda values: [round(100 * v, 1) for v in values[::50]]
    return {"every_50_steps_cm": cm(distances), "min_cm": round(100 * distances[low], 1),
            "min_step": low, "opening_at_min_cm": round(100 * openings[low], 1),
            "pot_raised_at_end_cm": round(100 * float(position[2] - start[2]), 1), "steps": len(states) - 1,
            "above_cm": cm(above), "aside_cm": cm(aside), "opening_cm": cm(openings),
            "pot_tilt_deg": [round(t) for t in tilt[::50]], "script_travel_above_grip_cm": round(100 * travel, 1)}


def main():
    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    out = {}
    for arg in sys.argv[1:]:
        seed, variant = (int(x) for x in arg.split(":"))
        for arm in ("native", "correct"):
            out[f"{arm} {seed} {variant}"] = row = path(suite, arm, seed, variant)
            print(arm, seed, variant, row, flush=True)
    (HERE / "check" / "hand_path.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
