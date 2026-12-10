"""The wrong object W per variant: an unused object of the scripted object's kind if the scene has one, else the unused
object closest in bounding-box volume, ties by distance to the scripted object at reset (design probe)."""
import json
from pathlib import Path

import numpy as np
import wam_interp.evaluations.LIBERO.runner as libero_runner
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS.environment import initial_states_for_variant
suite = libero_runner._get_suite("libero_10")
KIND = {"alphabet_soup_1": "can", "tomato_sauce_1": "can", "cream_cheese_1": "box", "butter_1": "box",
        "porcelain_mug_1": "mug", "red_coffee_mug_1": "mug", "white_yellow_mug_1": "mug"}
VARIANTS = [142, 311, 722, 1545, 1550, 232, 1685, 264, 271, 923, 1767, 290, 1553, 709, 174, 1666, 1670, 1766, 564, 1794, 2171, 599]
SCRIPTED = {"LIVING_ROOM_SCENE2_put_both_the_alphabet": "alphabet_soup_1", "LIVING_ROOM_SCENE2_put_both_the_cream": "cream_cheese_1",
            "LIVING_ROOM_SCENE5": "porcelain_mug_1", "LIVING_ROOM_SCENE6": "porcelain_mug_1", "LIVING_ROOM_SCENE1": "alphabet_soup_1"}
out = {}
for variant in VARIANTS:
    task = suite.get_task(variant)
    env = create_libero_environment(task, 128, 0); env.seed(0); env.reset()
    env.set_init_state(initial_states_for_variant(suite, variant)[0])
    inner = env.env; m, d = inner.sim.model._model, inner.sim.data._data
    o = next(v for k, v in SCRIPTED.items() if task.name.startswith(k))
    used = {g[1] for g in inner.parsed_problem["goal_state"]} | {g[2] for g in inner.parsed_problem["goal_state"]}
    def box(name):
        root = inner.obj_body_id[name]; lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            while b != 0 and b != root: b = m.body_parentid[b]
            if b != root or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0): continue
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
            w = corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
        return float(np.prod(hi - lo) * 1e6), (hi + lo) / 2
    vo, po = box(o)
    cands = {}
    for name in inner.objects_dict:
        if name in used or name.startswith(("basket", "plate")): continue
        v, p = box(name)
        cands[name] = {"volume_cm3": round(v), "ratio": round(max(v, vo) / min(v, vo), 3), "dist_m": round(float(np.linalg.norm((p - po)[:2])), 3)}
    same = [n for n in cands if n in KIND and KIND[n] == KIND[o]]
    w = min(same or cands, key=lambda n: (cands[n]["ratio"], cands[n]["dist_m"]))
    out[variant] = {"task": task.name, "O": o, "O_volume_cm3": round(vo), "W": w, "same_kind": bool(same), "candidates": cands}
    env.close()
json.dump(out, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
