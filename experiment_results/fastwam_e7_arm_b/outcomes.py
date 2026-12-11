"""What happened in each scripted-future episode, read from its saved simulator states.

usage: outcomes.py <output dir of e7_fastwam_scripted.py>

For every rollout under <dir>/ood/<arm>/rollouts: the first step at which the task's first object is in its region
and let go (the subgoal), the same for the wrong object, and the first object the gripper holds. Steps count from
the reset, warm-up included. Run with the scripts of the runner on the path. Writes <dir>/outcomes.json.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

from e7_pick_place import PickPlace, scripted_goal
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark


def episode(suite, path, seed, variant):
    task = suite.get_task(variant)
    env = create_libero_environment(task, 128, _episode_seed(seed, variant, 0))
    env.seed(_episode_seed(seed, variant, 0))
    env.reset()
    scripts = {arm: PickPlace(env, scripted_goal(env, task.name, arm == "wrong")) for arm in ("correct", "wrong")}
    states = np.load(path)["states"]
    out = {"steps": len(states) - 1, "subgoal_step": None, "wrong_step": None, "first_held": None,
           "first_held_step": None}
    for step, state in enumerate(states):
        env.env.sim.set_state_from_flattened(state)
        env.env.sim.forward()
        for key, arm in (("subgoal_step", "correct"), ("wrong_step", "wrong")):
            if out[key] is None and scripts[arm].placed():
                out[key] = step
        if out["first_held"] is None:
            held = next((name for name in scripts["correct"].geoms if scripts["correct"].carried(name)), None)
            if held is not None:
                out["first_held"], out["first_held_step"] = held, step
    out["scripted"] = {arm: script.obj for arm, script in scripts.items()}
    env.close()
    return out


def main():
    root = Path(sys.argv[1])
    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    rows = []
    for path in sorted(root.glob("ood/*/rollouts/seed*_*_0.npz")):
        seed, variant = (int(x) for x in re.match(r"seed(\d+)_(\d+)_0", path.name).groups())
        rows.append({"arm": path.parents[1].name, "seed": seed, "variant": variant,
                     **episode(suite, path, seed, variant)})
        print(rows[-1], flush=True)
    (root / "outcomes.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
