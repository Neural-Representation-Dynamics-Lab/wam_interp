"""How far Fast-WAM itself moves the other objects before its first object is in its region, in the successful
normal rollouts of first_place.json. Sets the limit of the script check. Writes policy_disturbance.json."""
import json
import os
from pathlib import Path

import numpy as np
import wam_interp.evaluations.LIBERO.runner as libero_runner
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "e7_fastwam"
suite = libero_runner._get_suite("libero_10")
out = []
for run in json.loads((HERE / "first_place.json").read_text()):
    variant, seed = run["variant"], run["seed"]
    path = next(p for p in (ROOT / s / "ood/normal/rollouts" / f"seed{seed}_{variant}_0.npz" for s in ("seeds", "eval"))
                if os.path.exists(p))
    states = np.load(path)["states"]
    first, placed = min(run["first_true"].items(), key=lambda item: item[1])
    env = create_libero_environment(suite.get_task(variant), 128, _episode_seed(seed, variant, 0))
    env.seed(_episode_seed(seed, variant, 0))
    env.reset()
    inner = env.env

    def positions(index):
        inner.sim.set_state_from_flattened(states[index])
        inner.sim.forward()
        return {name: inner.sim.data.body_xpos[inner.obj_body_id[name]].copy() for name in inner.objects_dict}

    before, after = positions(30), positions(placed)
    moved = {name: float(np.linalg.norm(after[name] - before[name])) for name in before if name != first}
    out.append({"base": run["base"], "variant": variant, "seed": seed, "first": first, "placed_at": placed,
                "others_moved_m": moved})
    env.close()
(HERE / "policy_disturbance.json").write_text(json.dumps(out, indent=1))
