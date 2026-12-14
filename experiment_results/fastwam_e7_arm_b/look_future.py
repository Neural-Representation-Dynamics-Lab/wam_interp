"""Sheets of the futures the script shows along a script-check run, built as the runner builds them.

usage: look_future.py <run .npz> <variant> <seed> <correct|wrong> <output .png> [first step] [steps between calls] [calls]

The run's actions are replayed from the runner's reset, so the controller and gripper are where they were. For
each call: the live observation and the eight frames the script's next 32 steps render to in the scene copy,
agentview above wrist. Needs the runner's scripts on the path.
"""

import sys

import numpy as np
from PIL import Image

import e7_future_ablation as e7
from e7_fastwam_rescue import SceneCopy
from e7_pick_place import PickPlace, scripted_goal
from wam_interp.evaluations._libero_rollout import LIBERO_DUMMY_ACTION, _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark, initial_states_for_variant


def main():
    path, variant, seed, arm, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    first, every, calls = (int(x) for x in (sys.argv[6:9] + ["30", "30", "5"][len(sys.argv) - 6:]))
    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    task, episode_seed = suite.get_task(variant), _episode_seed(seed, variant, 0)
    resolution = e7.PROTOCOL["camera_resolution"]
    live = create_libero_environment(task, resolution, episode_seed)
    live.seed(episode_seed)
    live.reset()
    live.set_init_state(initial_states_for_variant(suite, variant)[0])
    for _ in range(e7.PROTOCOL["num_steps_wait"]):
        obs = live.step(LIBERO_DUMMY_ACTION)[0]
    scene = SceneCopy(live, task, resolution, episode_seed, episode_seed)
    goal = scripted_goal(live, task.name, arm == "wrong")
    run = np.load(path)
    rows = []
    for step in range(min(len(run["actions"]), first + every * (calls - 1)) + 1):
        if step >= first and (step - first) % every == 0:
            apart = float(np.abs(live.get_sim_state() - run["states"][step]).max())
            script = PickPlace(scene.env, goal)
            future = scene.drive(lambda _, eef: script.action())
            scene.env.env.sim.forward()
            frames = [(obs["agentview_image"], obs["robot0_eye_in_hand_image"])] + scene.render(future, seed + step)
            rows.append(np.concatenate([np.concatenate([a[::-1], w[::-1]]) for a, w in frames], axis=1))
            print(f"step {step} replay apart {apart:.1e} holding {script.holding(script.obj)} "
                  f"placed {script.placed()} to region {script.distance():.3f} m")
        if step < len(run["actions"]):
            obs = live.step(run["actions"][step])[0]
    Image.fromarray(np.concatenate(rows)).save(out)
    scene.close()
    live.close()


if __name__ == "__main__":
    main()
