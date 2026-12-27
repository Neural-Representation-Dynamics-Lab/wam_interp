"""Simulator side of E1/E3: one LIBERO-10 start with exact snapshots, scripted reaches and render-only edits.

A Scene is one task and initial state after E7's 30 warm-up steps. Everything that follows (moving an object,
running a script, running a policy's actions) starts from an exact copy of a saved simulator state, so two runs that
get the same actions give the same trajectory. Colour and light edits change what the cameras see and nothing else.

robosuite samples its sensors early in each 50 ms control step, so the images and positions that env.step returns are
older than the simulator's state after the step. All images and positions here are taken at that same instant, which
makes them identical to what a policy gets in a normal LIBERO episode.
"""
import copy
import random
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
NOOP = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])


def original_tasks(names):
    """The original libero_10 tasks and their fixed initial states from the LIBERO-Plus checkout, whose own
    libero_10 suite lists variants (same as scripts/e7_future_ablation.original_tasks)."""
    import torch
    from libero.libero import get_libero_path
    from libero.libero.benchmark import Task, grab_language_from_filename

    out = []
    for name in names:
        task = Task(name=name, language=grab_language_from_filename("libero_10", f"{name}.bddl"), problem="Libero",
                    problem_folder="libero_10", bddl_file=f"{name}.bddl", init_states_file=f"{name}.pruned_init")
        path = Path(get_libero_path("init_states")) / "libero_10" / task.init_states_file
        out.append((task, torch.load(path, weights_only=False)))
    return out


def flip():
    from robosuite import macros
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

    return IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]


class Track:
    """What happened step by step: arm, objects (position and turn) and fingers."""

    def __init__(self, scene):
        self.scene, self.rows = scene, []
        self.add()

    def add(self):
        scene = self.scene
        self.rows.append((scene.eef(), scene.object_positions(), scene.object_quaternions(),
                          scene.robot_state()["gripper_position"]))

    def arrays(self):
        return dict(zip(("eef", "objects", "turns", "fingers"), (np.stack(x) for x in zip(*self.rows))))


class Base:
    """A state that runs start from: the exact state and the one a step earlier, so that the observation the policy
    gets there can be rendered again with any edit."""

    def __init__(self, before, after):
        self.before, self.after = before, after


class Scene:
    """One start. ``warm`` is the state after the warm-up steps, where E7's scripted runs start."""

    twin = None  # draws the look {"normal": True}
    remember = False  # with True, ``shots`` keeps where everything was drawn, for the look "freeze"
    drawn = None

    def __init__(self, task, initial_state, *, warmup=30, resolution=256, seed=0, episode_seed=None):
        from wam_interp.evaluations.LIBERO.environment import create_libero_environment, reset_to_initial_state

        random.seed(seed)
        np.random.seed(seed)
        self.task, self.instruction, self.seeds = task, task.language, (seed, episode_seed)
        self.env = create_libero_environment(task, resolution, seed)
        if episode_seed is not None:  # closed-loop episodes are seeded per trial, as the repository's runner does
            self.env.seed(episode_seed)
        self.inner = self.env.env
        reset_to_initial_state(self.env, initial_state, instruction=task.language, metadata={})
        self.sim, self.model = self.inner.sim, self.inner.sim.model
        # robosuite would render both cameras at every step. Frames are rendered here instead, only where they are
        # needed, at the instant the sensors are read.
        for name in self.inner._observables:
            if name.endswith("_image"):
                self.inner.modify_observable(name, "enabled", False)
        self.on_sense = None
        probe = self.inner._observables["robot0_eef_pos"]
        sensor = probe._sensor

        def sense(cache):
            if self.on_sense is not None:
                self.on_sense()
            return sensor(cache)

        sense.__modality__ = sensor.__modality__
        probe._sensor = sense
        self.objects = list(self.inner.obj_body_id)
        self.bodies = [self.inner.obj_body_id[name] for name in self.objects]
        self._parts = {}
        self.warm = self.hold(None, warmup)

    def close(self):
        if self.twin is not None:
            self.twin.close()
        self.env.close()

    # --- state ---------------------------------------------------------------------------------------------------
    def save(self):
        """Exact copy of the simulator state: all of MuJoCo's data plus what robosuite keeps outside it (controller
        goals, gripper command, counters, sensor timers). The repository's snapshot_state does the same through
        mujoco.mj_copyData, which the pinned MuJoCo 3.3.2 does not offer in Python."""
        inner = self.inner
        holders = [inner, *inner.robots, *[r.controller for r in inner.robots], *[r.gripper for r in inner.robots],
                   *inner._observables.values()]
        plain = (np.ndarray, np.generic, int, float, bool)
        return (copy.copy(self.sim.data._data),
                [(o, {k: copy.deepcopy(v) for k, v in vars(o).items() if isinstance(v, plain)}) for o in holders])

    def load(self, saved):
        data, holders = saved
        self.sim.data._data = copy.copy(data)
        for holder, values in holders:
            for key, value in values.items():
                setattr(holder, key, copy.deepcopy(value))

    def step(self, action, sense=None):
        """One 20 Hz control step; ``sense()`` runs once, when the simulator reads its sensors. LIBERO's done flag
        (the goal is met) is ignored here."""
        calls = []
        if sense is not None:
            def once():
                calls.append(True)
                sense()
            self.on_sense = once
        try:
            self.inner.step(np.asarray(action, dtype=np.float64))
        finally:
            self.on_sense = None
        if sense is not None and len(calls) != 1:
            raise RuntimeError(f"The simulator read its sensors {len(calls)} times in one control step")

    def hold(self, saved, steps):
        """``steps`` no-op steps from a saved state (None: from here) -> Base."""
        if saved is not None:
            self.load(saved)
        for _ in range(steps - 1):
            self.step(NOOP)
        before = self.save()
        self.step(NOOP)
        return Base(before, self.save())

    def eef(self):
        """End-effector position as the last observation reports it."""
        return np.array(self.inner._observables["robot0_eef_pos"].obs, np.float64)

    def robot_state(self):
        """Proprioception as the last observation reports it."""
        read = lambda name: np.array(self.inner._observables[name].obs)
        return {"eef_position": read("robot0_eef_pos"), "eef_quaternion": read("robot0_eef_quat"),
                "gripper_position": read("robot0_gripper_qpos")}

    def solved(self):
        return bool(self.env.check_success())

    def object_positions(self):
        return self.sim.data.body_xpos[self.bodies].copy()

    def object_quaternions(self):
        return self.sim.data.body_xquat[self.bodies].copy()

    def position(self, name):
        return self.sim.data.body_xpos[self.inner.obj_body_id[name]].copy()

    # --- cameras -------------------------------------------------------------------------------------------------
    def draw_here(self):
        """Make this scene's renderer the active one: another simulator in the same process may have taken over."""
        self.sim._render_context_offscreen.gl_ctx.make_current()

    def images(self, resolution):
        """Both cameras in the current state."""
        self.draw_here()
        sign = flip()
        return {key: self.sim.render(camera_name=name, width=resolution, height=resolution)[::sign].copy()
                for key, name in CAMERAS.items()}

    def spoil(self, images, seed):
        """LIBERO-Plus's sensor noise variants corrupt the front camera's picture after it is rendered. The same code
        (ControlEnv.step) on one set of images, with its random draws fixed by ``seed``; other scenes are untouched."""
        if not self.env.noise:
            return images
        state = np.random.get_state()
        try:
            np.random.seed(int(seed) % 2**32)
            frame = SimpleNamespace(step=lambda action: ({"agentview_image": images["agentview"]},))
            noisy = type(self.env).step(SimpleNamespace(noise=self.env.noise, env=frame), None)[0]["agentview_image"]
        finally:
            np.random.set_state(state)
        return {**images, "agentview": np.asarray(noisy, np.uint8)}

    def shots(self, wanted):
        """{key: images} for wanted = {key: (look options, resolution)}, all of the same instant. The look
        {"normal": True} is drawn by ``twin``, the same scene without its LIBERO-Plus change (views.Twin)."""
        out = {}
        if self.remember:
            self.drawn = self.places()
        for key, (look, resolution) in wanted.items():
            if look.get("normal"):
                out[key] = self.twin.images(self, resolution)
                continue
            with self.look(**look):
                out[key] = self.images(resolution)
        return out

    def observe(self, base, wanted):
        """The observation the policy has at ``base``: ({key: images}, proprioception)."""
        got = {}
        self.load(base.before)
        self.step(NOOP, lambda: got.update(self.shots(wanted)))
        return got, self.robot_state()

    def geom_ids(self, resolution, camera="agentview", scale=1, through_glass=False):
        """Geom id per pixel now (-1: none). With scale > 1 each pixel lists its scale x scale subpixels. With
        through_glass see-through geoms (the microwave's window) are left out, so what is behind them shows."""
        import mujoco

        self.draw_here()
        options, geom_group = self.sim._render_context_offscreen.vopt, self.model.geom_group
        groups, hidden = options.sitegroup, int(np.flatnonzero(options.geomgroup == 0)[-1])
        saved, saved_group = groups.copy(), geom_group.copy()
        alpha = np.where(self.model.geom_matid >= 0, self.model.mat_rgba[self.model.geom_matid, 3],
                         self.model.geom_rgba[:, 3])
        try:
            groups[:] = 0  # sites are invisible in the images but would punch holes in the id render
            if through_glass:
                geom_group[alpha < 0.99] = hidden
            size = resolution * scale
            seg = self.sim.render(camera_name=CAMERAS[camera], width=size, height=size, segmentation=True)
        finally:
            groups[:], geom_group[:] = saved, saved_group
        ids = np.where(seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 1], -1)
        if scale > 1:
            ids = ids.reshape(resolution, scale, resolution, scale).transpose(0, 2, 1, 3)
            ids = ids.reshape(resolution, resolution, scale * scale)
        return ids[::flip()].copy()

    # --- moving things -------------------------------------------------------------------------------------------
    def place(self, name, offset, turn=0.0):
        """Shift an object by offset (x, y) metres and turn it by ``turn`` radians about the vertical, in place."""
        joint = self.inner.objects_dict[name].joints[-1]
        q = np.array(self.sim.data.get_joint_qpos(joint), np.float64)
        q[:2] += np.asarray(offset, np.float64)
        if turn:
            w, x, y, z = q[3:7]
            c, s = np.cos(turn / 2), np.sin(turn / 2)
            q[3:7] = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
        self.sim.data.set_joint_qpos(joint, q)
        self.sim.data.set_joint_qvel(joint, np.zeros(6))
        self.sim.forward()

    def settled(self, saved, steps, name=None, offset=(0.0, 0.0), turn=0.0):
        """From a saved state: move one object (or none), let the scene settle -> (Base, report of what moved).

        The unmoved scene goes through the same settling steps, so the two differ in the moved object only."""
        self.load(saved)
        start = self.object_positions()
        if name is not None:
            self.place(name, offset, turn)
        placed, quats = self.object_positions(), self.object_quaternions()
        base = self.hold(None, steps)
        after, final = self.object_positions(), self.object_quaternions()
        tilt = 2 * np.degrees(np.arccos(np.clip(np.abs((quats * final).sum(-1)), 0, 1)))
        others = [i for i, other in enumerate(self.objects) if other != name]
        report = {"drift_m": float(np.linalg.norm(after - placed, axis=1).max()), "tilt_deg": float(tilt.max()),
                  "others_moved_m": float(np.linalg.norm((after - start)[others], axis=1).max())}
        if name is not None:
            report["moved_m"] = (after - start)[self.objects.index(name)].tolist()
        return base, report

    # --- running commands ----------------------------------------------------------------------------------------
    def run(self, base, commands, wanted=None, at=()):
        """Run commands from ``base``. commands: an array, or a function (step, observed end-effector) -> command.

        wanted = {key: (look options, resolution)} is rendered as observed at the steps in ``at`` (0 = at ``base``).
        Returns eef [n + 1, 3], objects [n + 1, k, 3], the commands, frames {key: {camera: [len(at), H, W, 3]}} and
        the number of substeps in which the robot touched the scene."""
        from wam_interp.experiments.simulator_libero import RobotContactCapture

        wanted, at, frames = wanted or {}, tuple(at), []
        shoot = lambda: frames.append(self.shots(wanted))
        if wanted and 0 in at:
            self.load(base.before)
            self.step(NOOP, shoot)
        self.load(base.after)
        n = 32 if callable(commands) else len(commands)
        eef, objects, used = [self.eef()], [self.object_positions()], []
        with RobotContactCapture(self.env) as contacts:
            contacts.enabled = True
            for step in range(1, n + 1):
                command = commands(step, eef[-1]) if callable(commands) else commands[step - 1]
                self.step(command, shoot if wanted and step in at else None)
                used.append(np.array(command, np.float64))
                eef.append(self.eef())
                objects.append(self.object_positions())
        out = {"eef": np.stack(eef), "objects": np.stack(objects), "commands": np.stack(used),
               "contacts": len(contacts.events)}
        if wanted:
            out["frames"] = {key: {camera: np.stack([f[key][camera] for f in frames]) for camera in CAMERAS}
                             for key in wanted}
        return out

    def reach(self, base, goal, controller, wanted=None, at=()):
        """The scripted reach of e1_simulator_pairs.run_reference from ``base`` to ``goal``, 32 steps."""
        from wam_interp.experiments.simulator_video import approach_command

        self.load(base.after)
        start = self.eef()
        out = self.run(base, lambda step, eef: approach_command(start, eef, goal, step, **controller), wanted, at)
        out["goal_error_m"] = float(np.linalg.norm(out["eef"][-1] - goal))
        out["object_motion_m"] = float(np.linalg.norm(out["objects"] - out["objects"][:1], axis=-1).max())
        return out

    # --- render-only edits --------------------------------------------------------------------------------------
    def material_ids(self, names):
        import mujoco

        native = self.model._model
        found = [mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_MATERIAL, name) for name in names]
        return [i for i in found if i >= 0]

    def material_geoms(self, names):
        return np.flatnonzero(np.isin(self.model.geom_matid, self.material_ids(names)))

    def object_geoms(self, name):
        root = self.inner.obj_body_id[name]
        out = []
        for geom in range(self.model.ngeom):
            body = int(self.model.geom_bodyid[geom])
            while body > 0 and body != root:
                body = int(self.model.body_parentid[body])
            if body == root:
                out.append(geom)
        return np.array(out, dtype=int)

    def part_geoms(self, part):
        """The geoms of the "arm" (robot, gripper and mount), of the "objects" (every object and fixture), or of "all"."""
        import mujoco

        if part == "all":
            return np.concatenate([self.part_geoms("arm"), self.part_geoms("objects")])
        if part not in self._parts:
            model, things, found = self.model._model, set(self.bodies), {"arm": [], "objects": []}
            for geom in range(model.ngeom):
                body = int(model.geom_bodyid[geom])
                while body > 0:
                    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
                    if body in things or name.startswith(("robot0", "gripper0", "mount0")):
                        found["objects" if body in things else "arm"].append(geom)
                        break
                    body = int(model.body_parentid[body])
            self._parts.update({key: np.array(value, dtype=int) for key, value in found.items()})
        return self._parts[part]

    PLACES = ("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat")

    def places(self):
        """Where everything is now, as the renderer reads it."""
        return {key: np.array(getattr(self.sim.data._data, key), copy=True) for key in self.PLACES}

    @contextmanager
    def look(self, tint=None, light=None, shift=None, hide=None, freeze=None):
        """While active, the listed materials are tinted (tint = (names, strength): green and blue times
        1 - strength), all lights are dimmed (light: times 1 - light), an object is drawn shifted
        (shift = (name, (x, y) in metres)) without being moved, the arm or all objects are left out of the picture
        (hide = "arm" or "objects"), or they are drawn where they were at another moment (freeze = ("arm", "objects" or
        "all", what ``places`` returned then)). The wrist camera sits on the hand, so it stands still with the arm."""
        model, head, data = self.model, self.model._model.vis.headlight, self.sim.data._data
        arrays = [model.mat_rgba, model.light_ambient, model.light_diffuse, model.light_specular, head.ambient,
                  head.diffuse, head.specular, self.sim.data.geom_xpos]
        if hide is not None:
            arrays.append(model.geom_group)
        if freeze is not None:
            arrays += [data.geom_xmat, data.cam_xpos, data.cam_xmat]
        saved = [np.array(array, copy=True) for array in arrays]
        try:
            if tint is not None:
                names, strength = tint
                ids = self.material_ids(names)
                if not ids:
                    raise ValueError(f"None of the materials {names} is in this scene")
                model.mat_rgba[ids, 1:3] *= 1.0 - strength
            if light is not None:
                for array in arrays[1:7]:
                    array[:] *= 1.0 - light
            if shift is not None:
                self.sim.data.geom_xpos[self.object_geoms(shift[0]), :2] += np.asarray(shift[1])
            if hide is not None:
                groups = self.sim._render_context_offscreen.vopt.geomgroup
                model.geom_group[self.part_geoms(hide)] = int(np.flatnonzero(groups == 0)[-1])  # a group that is not drawn
            if freeze is not None:
                part, places = freeze
                geoms = self.part_geoms(part)
                data.geom_xpos[geoms], data.geom_xmat[geoms] = places["geom_xpos"][geoms], places["geom_xmat"][geoms]
                if part != "objects":
                    camera = self.model.camera_name2id(CAMERAS["wrist"])
                    data.cam_xpos[camera], data.cam_xmat[camera] = places["cam_xpos"][camera], places["cam_xmat"][camera]
            yield self
        finally:
            for array, values in zip(arrays, saved):
                array[:] = values
