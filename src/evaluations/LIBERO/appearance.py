"""Render-only scene edits for LIBERO-Goal: material swaps and light scaling; physics fields untouched.

``apply(model, name)`` edits a raw ``mujoco.MjModel`` in place and returns an undo function. LIBERO's hard reset
reloads the model, so apply after a reset and undo before the next one. Names are from
assets/scenes/libero_tabletop_base_style.xml (LIBERO 8f1084e). Material swaps repoint geoms (geom_matid): editing
mat_texid renders on MuJoCo 3.16 but not on 3.9 (the cluster's version; checked locally).
"""

EDITS = {
    "table_as_floor": ("material", "table_texture", "floorplane"),   # table geoms get the floor material
    "floor_as_wall": ("material", "floorplane", "walls_mat"),        # floor geoms get the wall material
    "light_half": ("light", None, 0.5),                               # every light's diffuse x 0.5
}


def _material(model, name):
    import mujoco

    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
    if i < 0:
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, k) for k in range(model.nmat)]
        raise KeyError(f"material {name!r} not in the model; have {names}")
    return i


def apply(model, name):
    kind, target, arg = EDITS[name]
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
