"""What the script shows from states the policy reached, without a model.

usage: from_policy_states.py <output .json> <variant> [<variant> ...]

For each variant the normal rollout of seed 42 (explore/e7_fastwam/seeds/ood/normal) is replayed from the runner's
reset. Every 100 steps the scene copy takes the live state and the script drives it for 32 steps, as at a call of
e7_fastwam_scripted.py, once for O and once for W, until that object is placed in the replayed episode (the stop
rule). Records what the runner would record as shown, whether every action and state was finite, and any error.
Needs the runner's scripts on the path.
"""

import json
import sys
from pathlib import Path

import numpy as np

import e7_future_ablation as e7
from e7_fastwam_rescue import SceneCopy
from e7_pick_place import PickPlace, scripted_goal
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark, initial_states_for_variant

NORMAL = Path(__file__).resolve().parents[2] / "e7_fastwam/seeds/ood/normal/rollouts"
SEED, EVERY = 42, 100


def shown(live, scene, goal, step):
    script, actions = PickPlace(scene.env, goal), []

    def command(_, eef):
        actions.append(script.action())
        return actions[-1]

    before = PickPlace(live, goal).distance()
    states = scene.drive(command)
    scene.env.env.sim.forward()
    held = next((name for name in script.geoms if PickPlace(live, goal).holding(name)), None)
    return {"step": step, "object": goal[1], "live_holds": held,
            "finite": bool(np.isfinite(actions).all() and np.isfinite(states).all()),
            "largest_action": float(np.abs(np.array(actions)[:, :6]).max()),
            "to_region_m": [before, script.distance()], "holding": bool(script.holding(script.obj)),
            "placed": script.placed()}


def main():
    out, variants = Path(sys.argv[1]), [int(v) for v in sys.argv[2:]]
    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    resolution, rows = e7.PROTOCOL["camera_resolution"], []
    for variant in variants:
        task, seed = suite.get_task(variant), _episode_seed(SEED, variant, 0)
        run = np.load(NORMAL / f"seed{SEED}_{variant}_0.npz")
        live = create_libero_environment(task, resolution, seed)
        live.seed(seed)
        live.reset()
        live.set_init_state(initial_states_for_variant(suite, variant)[0])
        scene = SceneCopy(live, task, resolution, seed, seed)
        goals = {arm: scripted_goal(live, task.name, arm == "wrong") for arm in ("correct", "wrong")}
        done, apart = set(), 0.0
        for step, action in enumerate(run["actions"]):
            if step >= e7.PROTOCOL["num_steps_wait"] and (step - e7.PROTOCOL["num_steps_wait"]) % EVERY == 0:
                apart = max(apart, float(np.abs(live.get_sim_state() - run["states"][step]).max()))
                for arm, goal in goals.items():
                    if arm in done or PickPlace(live, goal).placed():
                        done.add(arm)
                        continue
                    try:
                        row = shown(live, scene, goal, step)
                    except Exception as error:  # the point of the check: see every failure
                        row = {"step": step, "object": goal[1], "error": repr(error)}
                    rows.append({"variant": variant, "arm": arm, **row})
                    print(rows[-1], flush=True)
            live.step(action)
        print(f"{variant} replayed {len(run['actions'])} steps, apart from the saved states by {apart:.1e}", flush=True)
        scene.close()
        live.close()
        out.write_text(json.dumps(rows, indent=1))
    bad = [row for row in rows if "error" in row or not row["finite"]]
    print(f"RESULT from policy states {len(rows)} calls, {len(bad)} with an error or a non-finite value", flush=True)


if __name__ == "__main__":
    main()
