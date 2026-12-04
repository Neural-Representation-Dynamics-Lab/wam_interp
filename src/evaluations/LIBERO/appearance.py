"""Render-only scene edits for LIBERO-Goal: material swaps, light scaling and hidden robot parts; physics fields untouched.

``apply(model, name)`` edits a raw ``mujoco.MjModel`` in place and returns an undo function. LIBERO's hard reset
reloads the model, so apply after a reset and undo before the next one. Names are from
assets/scenes/libero_tabletop_base_style.xml (LIBERO 8f1084e). Material swaps repoint geoms (geom_matid): editing
mat_texid renders on MuJoCo 3.16 but not on 3.9 (the cluster's version; checked locally).
"""
import numpy as np

EDITS = {
    "table_as_floor": ("material", "table_texture", "floorplane"),   # table geoms get the floor material
    "floor_as_wall": ("material", "floorplane", "walls_mat"),        # floor geoms get the wall material
    "light_half": ("light", None, 0.5),                               # every light's diffuse x 0.5
    "hide_links": ("hide", ("robot0_",), None),                       # arm base and links (robosuite body prefix)
    "hide_gripper": ("hide", ("gripper0_",), None),                   # hand and fingers
    "hide_robot": ("hide", ("robot0_", "gripper0_"), None),
}
HIDDEN_GROUP = 3   # mjvOption's default geomgroup draws groups 0-2; robosuite's offscreen context keeps the default


def hidden_geoms(model, name):
    """Geom ids of every body whose name starts with one of the edit's prefixes."""
    import mujoco

    prefixes = EDITS[name][1]
    bodies = [b for b in range(model.nbody)
              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(prefixes)]
    geoms = np.isin(model.geom_bodyid, bodies).nonzero()[0]
    if not len(geoms):
        raise KeyError(f"no geom on a body starting with {prefixes}")
    return geoms


def _material(model, name):
    import mujoco

    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
    if i < 0:
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, k) for k in range(model.nmat)]
        raise KeyError(f"material {name!r} not in the model; have {names}")
    return i


def apply(model, name):
    kind, target, arg = EDITS[name]
    if kind == "hide":                  # geom groups only set visibility (collisions use contype / conaffinity)
        geoms = hidden_geoms(model, name)
        old_group = model.geom_group[geoms].copy()
        model.geom_group[geoms] = HIDDEN_GROUP

        def undo():
            model.geom_group[geoms] = old_group
        return undo
    if kind == "material":
        dst, src = _material(model, target), _material(model, arg)
        geoms = (model.geom_matid == dst).nonzero()[0]
        if not len(geoms):
            raise KeyError(f"no geom uses material {target!r}")
        model.geom_matid[geoms] = src

        def undo():
            model.geom_matid[geoms] = dst
        return undo
    old = model.light_diffuse.copy()
    model.light_diffuse[:] = old * arg

    def undo():
        model.light_diffuse[:] = old
    return undo
