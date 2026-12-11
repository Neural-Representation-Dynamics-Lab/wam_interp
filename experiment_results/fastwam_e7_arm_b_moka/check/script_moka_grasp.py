"""Where the script grasps the moka pot in the script check runs, as policy_moka.py measures Fast-WAM's grasp: at
the first step both finger pads touch the pot, the geoms they touch, the grip site in the pot's frame and the tilt
of the fingers; and how upright the pot ends.

    python script_moka_grasp.py <script check folder> <seed>
"""
import json
import sys
from pathlib import Path

import numpy as np
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark


def main():
    folder, seed = Path(sys.argv[1]), int(sys.argv[2])
    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    records = json.loads((folder / f"check_seed{seed}.json").read_text())
    out = []
    for record in records:
        variant, name = record["variant"], record["goal"][1]
        states = np.load(folder / "runs" / f"seed{seed}_{variant}_{record['arm']}.npz")["states"]
        task = suite.get_task(variant)
        env = create_libero_environment(task, 128, _episode_seed(seed, variant, 0))
        env.seed(_episode_seed(seed, variant, 0))
        env.reset()
        inner = env.env
        sim, model = inner.sim, inner.sim.model
        robot = inner.robots[0]
        sides = [{model.geom_name2id(n) for n in robot.gripper.important_geoms[side]}
                 for side in ("left_fingerpad", "right_fingerpad")]
        geoms = {i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith(name + "_g")}
        body = model.body_name2id(inner.objects_dict[name].root_body)
        row = {"variant": variant, "passed": record["passed"], "pinch_step": None}
        for t, state in enumerate(states):
            sim.set_state_from_flattened(state)
            sim.forward()
            contacts = [(c.geom1, c.geom2) for c in sim.data.contact[:sim.data.ncon]]
            if all(any({a, b} & side and {a, b} & geoms for a, b in contacts) for side in sides):
                origin, rot = sim.data.body_xpos[body], sim.data.body_xmat[body].reshape(3, 3)
                site = robot.eef_site_id
                frame = sim.data.site_xmat[site].reshape(3, 3)
                touched = sorted({model.geom_id2name(g) for a, b in contacts for g in (a, b)
                                  if {a, b} & (sides[0] | sides[1]) and g in geoms})
                row.update({"pinch_step": t, "pads_touch": touched,
                            "grip_in_pot_frame_m": ((sim.data.site_xpos[site] - origin) @ rot).round(4).tolist(),
                            "tilt_deg": float(np.degrees(np.arccos(np.clip(-frame[2, 2], -1, 1))))})
                break
        sim.set_state_from_flattened(states[-1])
        sim.forward()
        row["pot_upright_end_deg"] = float(np.degrees(np.arccos(np.clip(sim.data.body_xmat[body][8], -1, 1))))
        out.append(row)
        env.close()
        print(row, flush=True)
    (folder / f"moka_grasp_seed{seed}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
