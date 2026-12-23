"""Per-requirement geometry labels. No simulator dependency in the image reader."""

from __future__ import annotations

import numpy as np

# Each slot holds a signed physical margin, with positive values inside the
# boundary. Missing constraints remain NaN. A zero alone does not encode strictness.
CHANNELS = (
    "x distance",
    "y distance",
    "height minimum",
    "height maximum",
    "radius",
    "height",
    "joint",
    "switch",
    "contact",
)
SCALES = (30.0, 30.0, 15.0, 15.0, 15.0, 15.0, 100.0, 250.0, 1.0)


def signed_values(rows, groups):
    """Minimum over objects required by a single question, e.g. two pots."""
    out = np.full((2, len(CHANNELS)), np.nan, dtype=np.float32)
    for unit, ids in enumerate(groups):
        for name, value, op, bound in rows:
            if int(name.split()[1]) - 1 not in ids:
                continue
            (j,) = [i for i, field in enumerate(CHANNELS) if name.endswith(" " + field)]
            if op not in (">", ">=", "<"):
                raise ValueError("Unexpected operator")
            margin = bound - value if op == "<" else value - bound
            if CHANNELS[j] == "contact":
                margin = 1.0 if value > bound else -1.0
            out[unit, j] = np.fmin(margin, out[unit, j])
        if not np.isfinite(out[unit]).any():
            raise ValueError("Missing geometry for question")
    return out


def project_box(points, camera):
    """Normalized upright xyxy extent of a projected 3D envelope, before occlusion."""
    extrinsic = np.asarray(camera["world_to_cam"])
    p = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    if (p[:, 2] <= 0).any():
        raise ValueError("Geometry behind camera")
    z = p @ np.asarray(camera["K"]).T
    xy = (z[:, :2] / z[:, 2:] + 0.5) / [camera["W"], camera["H"]]
    return np.r_[xy.min(0), xy.max(0)].clip(0.0, 1.0)


CORNERS = np.asarray([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])


def geometry_sources(core, goals, groups):
    """Prepare the moving-object and destination envelopes once per scene.

    Use visual meshes when available, otherwise physical geometry. For a
    drawer, door or switch, restrict to bodies moved by the target joint.
    """
    model = core.sim.model._model
    data = core.sim.data

    def obj_geoms(name, joint):
        if joint:
            obj = core.object_sites_dict[name] if name in core.object_sites_dict else core.get_object(name)
            root = int(model.jnt_bodyid[model.joint(obj.joints[0]).id])
        else:
            root = model.body(core.get_object(name).root_body).id
        bodies = {root}
        for k, parent in enumerate(model.body_parentid):
            if parent in bodies:
                bodies.add(k)
        ids = np.flatnonzero(np.isin(model.geom_bodyid, list(bodies)))
        visual = ids[(model.geom_group[ids] == 1) & (model.geom_rgba[ids, 3] > 0)]
        ids = visual if len(visual) else ids
        if not len(ids):
            raise ValueError(f"No geometries for {name}")
        box = model.geom_aabb[ids]
        local = box[:, None, :3] + CORNERS[None] * box[:, None, 3:]

        def points():
            rot = data.geom_xmat[ids].reshape(-1, 3, 3)
            return (local @ rot.transpose(0, 2, 1) + data.geom_xpos[ids, None]).reshape(-1, 3)

        return points

    def site_points(name):
        size = np.asarray(core.object_sites_dict[name].size)

        def points():
            rot = data.get_site_xmat(name)
            center = core.object_states_dict[name].get_geom_state()["pos"]
            return (CORNERS * size) @ rot.T + center

        return points

    sources = []
    for indices in groups:
        moving, destination = [], []
        for i in indices:
            op, name, *dest = goals[i]
            moving.append(obj_geoms(name, op in ("turnon", "close")))
            if dest:
                d = dest[0]
                destination.append(site_points(d) if d in core.object_sites_dict else obj_geoms(d, False))
        sources.append((moving, destination))

    def boxes(camera):
        labels = np.full((2, 2, 4), np.nan, dtype=np.float32)
        for unit, pair in enumerate(sources):
            for role, providers in enumerate(pair):
                if providers:
                    labels[unit, role] = project_box(np.concatenate([f() for f in providers]), camera)
        return labels

    return boxes
