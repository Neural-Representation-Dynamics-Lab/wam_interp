"""What happened in each moka pot episode, read from its saved simulator states.

usage: outcomes_moka.py <output dir of e7_fastwam_scripted.py>

For every rollout under <dir>/ood/<arm>/rollouts: the first step at which the task's first step holds (the stove
on, or moka_pot_2 on the stove), the first step at which moka_pot_1 is on the stove (the subgoal, its goal
predicate; success ends the episode at that step, often before the gripper opens) and on it and let go, and the
first pinch of moka_pot_1 (both finger pads on it) with whether a pad is on its handle then. Steps count from
the reset, warm-up included. Run with the scripts of the runner on the path. Writes <dir>/outcomes.json.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

from e7_pick_place import PickPlace, scripted_after, scripted_goal
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark

POT = "moka_pot_1"
HANDLE = {f"{POT}_g{i}" for i in range(11, 16)}


def episode(suite, path, seed, variant):
    task = suite.get_task(variant)
    env = create_libero_environment(task, 128, _episode_seed(seed, variant, 0))
    env.seed(_episode_seed(seed, variant, 0))
    env.reset()
    inner = env.env
    sim, model = inner.sim, inner.sim.model
    script = PickPlace(env, scripted_goal(env, task.name, False))
    if script.obj != POT:
        raise SystemExit(f"{task.name} scripts {script.obj}, not {POT}")
    after = list(scripted_after(task.name))
    pads = [{model.geom_name2id(n) for n in inner.robots[0].gripper.important_geoms[side]}
            for side in ("left_fingerpad", "right_fingerpad")]
    pot = {i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith(POT + "_g")}
    states = np.load(path)["states"]
    out = {"steps": len(states) - 1, "first_step": None, "subgoal_step": None, "let_go_step": None,
           "pinch_step": None, "pinch_on_handle": None}
    for step, state in enumerate(states):
        sim.set_state_from_flattened(state)
        sim.forward()
        if out["first_step"] is None and inner._eval_predicate(after):
            out["first_step"] = step
        if out["subgoal_step"] is None and inner._eval_predicate(list(script.goal)):
            out["subgoal_step"] = step
        if out["let_go_step"] is None and script.placed():
            out["let_go_step"] = step
        if out["pinch_step"] is None:
            touching = [{a, b} for a, b in ((c.geom1, c.geom2) for c in sim.data.contact[:sim.data.ncon])
                        if {a, b} & pot]
            if all(any(pair & side for pair in touching) for side in pads):
                names = {model.geom_id2name(g) for pair in touching for g in pair
                         if g in pot and any(pair & side for side in pads)}
                out["pinch_step"], out["pinch_on_handle"] = step, bool(names & HANDLE)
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
