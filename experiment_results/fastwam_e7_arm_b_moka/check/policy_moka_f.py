"""Where Fast-WAM's normal rollouts of the moka pot F variants (9, 23, 1871; seeds 42 to 51) get to, success or
not: the first step each goal predicate holds and the first moka pot pinch (both finger pads on one pot)."""
import glob
import json
from pathlib import Path

import numpy as np
import wam_interp.evaluations.LIBERO.runner as libero_runner
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment

ROOT = "/home/infidea/jiwon-file/research/NRDL/wam-proj/explore/e7_fastwam/"
HERE = Path(__file__).resolve().parent
F = (9, 23, 1871)


def main():
    suite = libero_runner._get_suite("libero_10")
    runs = []
    for f in glob.glob(ROOT + "seeds/ood/normal/*.json") + glob.glob(ROOT + "eval/ood/normal/*.json"):
        d = json.load(open(f))
        seed = d["config"]["seed"]
        rdir = f.rsplit("/", 1)[0] + "/rollouts/"
        for e in d["trials"]:
            if e["task_id"] in F:
                runs.append((e["task_id"], seed, e["success"], rdir + f"seed{seed}_{e['task_id']}_0.npz"))
    out = []
    for variant, seed, success, path in sorted(runs):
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
        mokas = [name for name in inner.objects_dict if name.startswith("moka_pot")]
        geoms = {name: {i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith(name + "_g")}
                 for name in mokas}
        first, pinch = {}, {}
        for t, s in enumerate(states):
            sim.set_state_from_flattened(s)
            sim.forward()
            for g in goals:
                key = " ".join(g)
                if key not in first and inner._eval_predicate(g):
                    first[key] = t
            contacts = [(c.geom1, c.geom2) for c in sim.data.contact[:sim.data.ncon]]
            for name in mokas:
                if name not in pinch and all(any({a, b} & side and {a, b} & geoms[name] for a, b in contacts)
                                             for side in sides):
                    pinch[name] = t
        out.append({"variant": variant, "seed": seed, "success": success, "steps": len(states),
                    "first_true": first, "first_pinch": pinch})
        env.close()
        print(variant, seed, success, len(states), first, pinch, flush=True)
    json.dump(out, open(HERE / "policy_moka_f.json", "w"), indent=1)


if __name__ == "__main__":
    main()
