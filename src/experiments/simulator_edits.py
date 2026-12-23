"""Render-only scene edits at the native camera-sensor call (SEM2b, tasks/corr2.md).

At every agentview / wrist render this records the native image, segmentation masks of the robot and of each named
object, and the same frame rendered with each object hidden (its geoms moved to a render group the camera skips).
Physics and the returned image are untouched (checked per call). tint() and patch() build the image-space arm edit
and its equal-area, static scene control from the masks.
"""
from contextlib import AbstractContextManager

import numpy as np

CAMERAS = {"agentview": "agentview", "robot0_eye_in_hand": "wrist"}


def descendant_geoms(model, roots):
    """Geom ids of the bodies under (and including) the root body ids."""
    bodies = []
    for b in range(model.nbody):
        node = b
        while node > 0:
            if node in roots:
                bodies.append(b)
                break
            node = int(model.body_parentid[node])
    return np.flatnonzero(np.isin(model.geom_bodyid, bodies))


class EditCapture(AbstractContextManager):
    # run_reference's appearance interface; it sets enabled every step, this capture records every render.
    enabled = False
    material_id = -1

    def __init__(self, env, objects):
        import mujoco
        from robosuite import macros
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
        self.sim = env.sim
        model = self.sim.model
        self.convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        self.geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        self.objects = {name: descendant_geoms(model, {env.env.obj_body_id[name]}) for name in objects}
        robot = {mujoco.mj_name2id(model._model, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("robot0_base", "gripper0_right_gripper")}
        if -1 in robot:
            raise ValueError("Missing robot/gripper body")
        self.robot = descendant_geoms(model, robot)
        self.geom_ids = np.concatenate([self.robot, *self.objects.values()])
        vopt = self.sim._render_context_offscreen.vopt
        self.hidden = int(np.flatnonzero(vopt.geomgroup == 0)[0])
        if np.any((model.site_rgba[:, 3] > 0) & (vopt.sitegroup[model.site_group] > 0)):
            raise ValueError("Visible diagnostic sites unsupported")
        self.records = {cam: [] for cam in CAMERAS.values()}

    snapshot = lambda self: {k: np.array(getattr(self.sim.data, k), copy=True)
                             for k in ("qpos", "qvel", "ctrl", "body_xpos", "body_xquat", "cam_xpos", "cam_xmat")}

    def __enter__(self):
        self.render = self.sim.render
        self.sim.render = self._render
        return self

    def __exit__(self, *exc):
        self.sim.render = self.render

    def _render(self, *args, **kwargs):
        image = self.render(*args, **kwargs)
        cam = CAMERAS.get(kwargs.get("camera_name"))
        if cam is None or kwargs.get("depth") or kwargs.get("segmentation"):
            return image
        before, time = self.snapshot(), float(self.sim.data.time)
        groups = self.sim._render_context_offscreen.vopt.sitegroup
        saved = groups.copy()
        try:
            groups[:] = 0  # zero-alpha diagnostic sites would punch holes in the ID render (simulator_libero.py)
            seg = self.render(*args, **{**kwargs, "segmentation": True})
        finally:
            groups[:] = saved
        mask = lambda ids: (seg[..., 0] == self.geom_type) & np.isin(seg[..., 1], ids)
        removed = {}
        model = self.sim.model
        for name, ids in self.objects.items():
            native = model.geom_group[ids].copy()
            try:
                model.geom_group[ids] = self.hidden
                removed[name] = self.render(*args, **kwargs)
            finally:
                model.geom_group[ids] = native
        if not np.array_equal(image, self.render(*args, **kwargs)):
            raise RuntimeError("Edit restoration changed the render")
        after = self.snapshot()
        if any(not np.array_equal(before[k], after[k]) for k in before) or self.sim.data.time != time:
            raise RuntimeError("Rendering changed physics or camera geometry")
        c = self.convention
        self.records[cam].append({"rgb": image[::c].copy(), "robot": mask(self.robot)[::c].copy(),
                                  "masks": {n: mask(ids)[::c].copy() for n, ids in self.objects.items()},
                                  "removed": {n: v[::c].copy() for n, v in removed.items()}, "time": time})
        return image


def dilate(mask):
    """[..., H, W] bool grown by one pixel (3 x 3 neighbourhood)."""
    out = mask.copy()
    out[..., 1:, :] |= mask[..., :-1, :]
    out[..., :-1, :] |= mask[..., 1:, :]
    grown = out.copy()
    out[..., :, 1:] |= grown[..., :, :-1]
    out[..., :, :-1] |= grown[..., :, 1:]
    return out


def reach(changed, mask, limit=8):
    """Largest Chebyshev distance (px) from the mask of any changed pixel ([T, H, W] vs [H, W]); limit + 1 = farther."""
    grown, d = mask, 0
    while (changed & ~grown).any():
        if d == limit:
            return limit + 1
        grown, d = dilate(grown), d + 1
    return d


def restore(native, removed, robot, obj):
    """Removal render with robot pixels farther than 1 px from the object (any frame) copied back from the native render.

    Hiding an object can still change robot pixels away from it (shadow map); only its edge pixels may change.
    native, removed [T, H, W, 3]; robot [T, H, W]; obj [T, H, W] -> (edited, restored mask [T, H, W]).
    """
    keep = robot & ~dilate(obj.any(0))
    out = removed.copy()
    out[keep] = native[keep]
    return out, keep & (removed != native).any(-1)


def tint(rgb, mask, factor):
    """[H, W, 3] uint8 with the mask's pixels multiplied by the RGB factor, rounded."""
    out = rgb.copy()
    out[mask] = np.round(rgb[mask] * np.asarray(factor)).clip(0, 255).astype(np.uint8)
    return out


def mirror(arm):
    """Left-right mirror of the arm mask's centroid, (row, column)."""
    ys, xs = np.nonzero(arm)
    return ys.mean(), arm.shape[1] - 1 - xs.mean()


def patch(scene, arm, center):
    """Equal-area control mask: the scene pixels nearest a fixed center (a static patch, so it adds no motion)."""
    out = np.zeros_like(scene)
    k = int(arm.sum())
    if k == 0:
        return out
    cy, cx = center
    sy, sx = np.nonzero(scene)
    pick = np.lexsort((sx, sy, (sy - cy) ** 2 + (sx - cx) ** 2))[:k]  # ties by row, then column
    out[sy[pick], sx[pick]] = True
    return out
