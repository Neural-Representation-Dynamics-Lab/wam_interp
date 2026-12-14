"""The script's own mug grasp in the same terms as policy_mug_grasp.py, from the script check runs of the plate
variants (the white mug, the correct arm).

usage: script_mug_grasp.py <seed> [<script check folder>]  (default: the pilot's, explore/e7_armB_scripted/script_check)
"""
import json
import sys
from pathlib import Path

import numpy as np
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark

import e7_future_ablation as e7
import e7_pick_place as pp
from policy_mug_grasp import MUG, describe, grip, mug_frame

HERE = Path(__file__).resolve().parent


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 52
    runs = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "script_check"
    records = json.load(open(runs / f"check_seed{seed}.json"))
    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    out = []
    for r in records:
        if r["arm"] != "correct" or r["goal"][1] != MUG:
            continue
        variant = r["variant"]
        states = np.load(runs / "runs" / f"seed{seed}_{variant}_correct.npz")["states"]
        task = suite.get_task(variant)
        env = create_libero_environment(task, e7.PROTOCOL["camera_resolution"], _episode_seed(seed, variant, 0))
        env.seed(_episode_seed(seed, variant, 0))
        env.reset()
        script = pp.PickPlace(env, pp.scripted_goal(env, task.name))
        sim = env.env.sim

        def at(i):
            sim.set_state_from_flattened(states[i])
            sim.forward()

        t = next((i for i in range(len(states)) if (at(i) or script.holding(MUG))), None)
        record = {"variant": variant, "seed": seed, "grasp_step": t}
        if t is not None:
            record["grasp"] = describe(script)
            centre, _, _, _, _ = mug_frame(script)
            point, _ = grip(script)
            approach = {}
            for back in (10, 20):
                at(max(t - back, 0))
                eef, _ = grip(script)
                approach[f"{back}_before"] = {"above_m": float(eef[2] - point[2]),
                                              "aside_m": float(np.linalg.norm((eef - point)[:2])),
                                              "outward_m": float((eef - point)[:2] @ pp.horizontal(point - centre)[:2])}
            record["approach"] = approach
        out.append(record)
        env.close()
        print(variant, t, {k: round(v, 3) if isinstance(v, float) else v for k, v in record.get("grasp", {}).items()},
              flush=True)
    json.dump(out, open(runs / f"mug_grasp_seed{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
