"""What Fast-WAM does first in its successful normal rollouts of the moka pot tasks (2 and 8, seeds 42 to 51), and
how it grasps the moka pot. Design probe for the moka pot arm B, no policy outcome used beyond success.

Per rollout: the first step each goal predicate holds, the first object grasped and when (the simulator's grasp
check, and the first step both finger pads touch the same moka pot, its pinch), and at that pinch the moka pot
geoms the pads touch, the grip site in the pot's own frame, and the tilt of the fingers.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import wam_interp.evaluations.LIBERO.runner as libero_runner
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment

ROOT = "/home/infidea/jiwon-file/research/NRDL/wam-proj/explore/e7_fastwam/"
HERE = Path(__file__).resolve().parent
TASKS = {"KITCHEN_SCENE3_turn_on_the_stove": 2, "KITCHEN_SCENE8_put_both_moka_pots": 8}


def main():
    suite = libero_runner._get_suite("libero_10")
    runs = []
    for f in glob.glob(ROOT + "seeds/ood/normal/*.json") + glob.glob(ROOT + "eval/ood/normal/*.json"):
        d = json.load(open(f))
        seed = d["config"]["seed"]
        rdir = f.rsplit("/", 1)[0] + "/rollouts/"
        for e in d["trials"]:
            base = [t for p, t in TASKS.items() if e["name"].startswith(p)]
            if base and e["success"]:
                runs.append((base[0], e["task_id"], seed, rdir + f"seed{seed}_{e['task_id']}_0.npz", e["category"]))
    print(len(runs), "successful rollouts", file=sys.stderr)
    out = []
    for base, variant, seed, path, category in sorted(runs, key=lambda r: (r[1], r[2])):
        states = np.load(path)["states"]
        task = suite.get_task(variant)
        env = create_libero_environment(task, 128, _episode_seed(seed, variant, 0))
        env.seed(_episode_seed(seed, variant, 0))
        env.reset()
        inner = env.env
        sim, model = inner.sim, inner.sim.model
        robot = inner.robots[0]
        goals = inner.parsed_problem["goal_state"]
        sides = [{model.geom_name2id(n) for n in robot.gripper.important_geoms[side]}
                 for side in ("left_fingerpad", "right_fingerpad")]
        pads = sides[0] | sides[1]
        mokas = {name: obj for name, obj in inner.objects_dict.items() if name.startswith("moka_pot")}
        geoms = {name: {i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith(name + "_g")}
                 for name in mokas}
        first, grasp, pinch = {}, None, None
        for t, s in enumerate(states):
            sim.set_state_from_flattened(s)
            sim.forward()
            for g in goals:
                key = " ".join(g)
                if key not in first and inner._eval_predicate(g):
                    first[key] = t
            if grasp is None:
                for name, obj in inner.objects_dict.items():
                    if inner._check_grasp(gripper=robot.gripper, object_geoms=obj):
                        grasp = (name, t)
                        break
            if pinch is None:
                contacts = [(c.geom1, c.geom2) for c in sim.data.contact[:sim.data.ncon]]
                for name in mokas:
                    if all(any({a, b} & side and {a, b} & geoms[name] for a, b in contacts) for side in sides):
                        pinch = (name, t)
                        break
        record = {"base": base, "variant": variant, "seed": seed, "category": category, "steps": len(states),
                  "first_true": first, "first_grasp": grasp, "first_pinch": pinch}
        if pinch:
            name, t = pinch
            sim.set_state_from_flattened(states[t])
            sim.forward()
            body = model.body_name2id(mokas[name].root_body)
            origin, rot = sim.data.body_xpos[body].copy(), sim.data.body_xmat[body].reshape(3, 3).copy()
            site = robot.eef_site_id
            eef = sim.data.site_xpos[site].copy()
            frame = sim.data.site_xmat[site].reshape(3, 3)
            touched = sorted({model.geom_id2name(g) for c in sim.data.contact[:sim.data.ncon]
                              for g in (c.geom1, c.geom2) if {c.geom1, c.geom2} & pads and g in geoms[name]})
            record["grasp"] = {"pads_touch": touched, "grip_in_pot_frame_m": ((eef - origin) @ rot).round(4).tolist(),
                               "pot_upright_deg": float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1)))),
                               "tilt_deg": float(np.degrees(np.arccos(np.clip(-frame[2, 2], -1, 1)))),
                               "opening_m": float(abs(sim.data.qpos[robot._ref_gripper_joint_pos_indexes[0]]
                                                       - sim.data.qpos[robot._ref_gripper_joint_pos_indexes[1]]))}
        out.append(record)
        env.close()
        print(base, variant, seed, first, grasp, pinch, record.get("grasp", {}).get("pads_touch"), flush=True)
    json.dump(out, open(HERE / "policy_moka.json", "w"), indent=1)


if __name__ == "__main__":
    main()
