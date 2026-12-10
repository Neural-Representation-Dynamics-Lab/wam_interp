"""Which task object Fast-WAM places first in its successful normal rollouts, and its pace (design probe)."""
import glob, json, sys
from pathlib import Path

import numpy as np
import wam_interp.evaluations.LIBERO.runner as libero_runner
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment

ROOT = "/home/infidea/jiwon-file/research/NRDL/wam-proj/explore/e7_fastwam/"
TASKS = {"LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato": 0, "LIVING_ROOM_SCENE2_put_both_the_cream_cheese": 1,
         "LIVING_ROOM_SCENE5": 4, "LIVING_ROOM_SCENE6": 6, "LIVING_ROOM_SCENE1": 7}
suite = libero_runner._get_suite("libero_10")
runs = []
for f in glob.glob(ROOT + "seeds/ood/normal/*.json") + glob.glob(ROOT + "eval/ood/normal/*.json"):
    d = json.load(open(f)); seed = d["config"]["seed"]; rdir = f.rsplit("/", 1)[0] + "/rollouts/"
    for e in d["trials"]:
        base = [t for p, t in TASKS.items() if e["name"].startswith(p)]
        if base and e["success"]:
            runs.append((base[0], e["task_id"], seed, rdir + f"seed{seed}_{e['task_id']}_0.npz", e["category"]))
print(len(runs), file=sys.stderr)
out = []
for base, variant, seed, path, category in sorted(runs, key=lambda r: (r[1], r[2])):
    r = np.load(path); states, actions = r["states"], r["actions"]
    task = suite.get_task(variant)
    env = create_libero_environment(task, 128, _episode_seed(seed, variant, 0))
    env.seed(_episode_seed(seed, variant, 0)); env.reset()
    inner = env.env; sim = inner.sim; rob = inner.robots[0]
    goals = inner.parsed_problem["goal_state"]
    first, grasp_first, eef = {}, None, []
    for t, s in enumerate(states):
        sim.set_state_from_flattened(s); sim.forward()
        eef.append(sim.data.site_xpos[rob.eef_site_id].copy())
        for g in goals:
            if g[1] not in first and inner._eval_predicate(g):
                first[g[1]] = t
        if grasp_first is None:
            for name, obj in inner.objects_dict.items():
                if inner._check_grasp(gripper=rob.gripper, object_geoms=obj):
                    grasp_first = (name, t); break
    eef = np.array(eef); step = np.linalg.norm(np.diff(eef, axis=0), axis=1)
    pos = np.abs(actions[:, :3]).max(1)
    out.append({"base": base, "variant": variant, "seed": seed, "category": category, "first_true": first,
                "first_grasp": grasp_first, "goals": [list(g) for g in goals], "steps": len(actions),
                "eef_step_m": np.percentile(step[30:], [50, 90, 99]).round(4).tolist(),
                "pos_action_max": np.percentile(pos[30:], [50, 90, 99]).round(3).tolist(),
                "gripper_values": sorted(set(np.round(actions[30:, 6], 2).tolist()))[:6]})
    env.close()
json.dump(out, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
