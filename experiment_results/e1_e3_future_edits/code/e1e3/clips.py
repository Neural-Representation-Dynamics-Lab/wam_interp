"""Builds and checks the clips of the full run, on the CPU. Three kinds of pack, one file per start:

  calibration  the moved target and every colour and light edit at several strengths, on initial states 0-4. The models'
               video encoders then say which strength changes the video as much as the moved target does
  cells/MODEL  every future and live view of the one-chunk tests, with that model's strengths and clip format
  grasp        four scripted mug grasps from just above the mug, and the same start with the mug turned by 180 degrees
"""
import json

import numpy as np

from .common import WORK, plain, write_npz
from .pick_place import POSITION_CAP, POSITION_SCALE, PickPlace, capped, horizontal
from .scenes import FORMATS, Edits, hover, object_check, parse, surface_check, valid_reach
from .sim import CAMERAS, Base, Scene

SURFACES = ("table", "wall", "light")


def open_scene(proto, tasks, task_id, state, **options):
    return Scene(tasks[task_id][0], tasks[task_id][1][state], warmup=proto["warmup_steps"], **options)


def strengths_of(model, task_id):
    """The frozen edit strengths of a model for a task (written by e1e3.calibrate)."""
    table = json.loads((WORK / "results" / "strengths" / f"{model}.json").read_text())
    return {key: table[str(task_id)][key]["strength"] for key in SURFACES}


def save(path, arrays, meta):
    write_npz(path, {**arrays, "meta": np.array(json.dumps(meta, default=plain))})
    return meta


def put(arrays, name, form, frames):
    for camera in CAMERAS:
        arrays[f"{name}/{form}/{camera}"] = frames[camera]


# --- calibration -----------------------------------------------------------------------------------------------------
def calibration_pack(proto, tasks, name, path):
    task_id, state = parse(name)
    scene = open_scene(proto, tasks, task_id, state)
    try:
        row = proto["full"]["starts"].get(name)
        meta = {"unit": name, "task": task_id, "state": state, "valid": True, "target": row is not None, "looks": {}}
        arrays, looks = {}, {"plain": {}}
        if row is not None:
            edits = Edits(proto, scene, task_id, state)
            edits.again(row)
            base, goal = edits.bases["plain"], edits.goal0
        else:  # tasks 2 and 8, or a start whose target cannot be moved: only the surfaces
            base, _ = scene.settled(scene.warm.after, proto["settle_steps"])
            scene.load(base.after)
            goal = hover(scene, proto, next(iter(proto["pairs"][str(task_id)].values())))
        for key in SURFACES:
            for strength in proto["full"]["calibration_strengths"]:
                look = {"light": strength} if key == "light" else {"tint": (proto["surfaces"][key], strength)}
                looks[f"{key}:{strength}"] = look
                meta["looks"][f"{key}:{strength}"] = [key, strength]
        for form, (resolution, steps) in FORMATS.items():
            wanted = {key: (look, resolution) for key, look in looks.items()}
            frames = scene.reach(base, goal, proto["reach"]["controller"], wanted, steps)["frames"]
            for key in looks:
                put(arrays, key, form, frames[key])
            if meta["target"]:
                moved = scene.reach(edits.bases["target"], edits.goal1, edits.controller, {"plain": ({}, resolution)},
                                    steps)["frames"]["plain"]
                put(arrays, "target", form, moved)
        return save(path, arrays, meta)
    finally:
        scene.close()


# --- one-chunk tests -------------------------------------------------------------------------------------------------
def slowed(proto):
    """The steps of the scripted reach that each re-timed clip shows at its nine frames: early shows the whole path in
    half the time and then stands still, late stands still and then shows it in half the time (both as TM2), slow shows
    the first half of the path at half speed."""
    last = FORMATS["256"][1][-1]
    steps = FORMATS["256"][1]
    return {"early": [min(2 * s, last) for s in steps], "late": [max(0, 2 * s - last) for s in steps],
            "slow": [s // 2 for s in steps]}


class Futures:
    """All clips of one start: name -> (start state, reach goal, look)."""

    def __init__(self, proto, edits, model, strengths):
        self.edits, self.scene, self.model, self.missing = edits, edits.scene, model, {}
        self.surfaces = SURFACES if model == "openwam" else ("table", "wall")
        self.table = {"T0A0": ("plain", edits.goal0, {}), "T0A1": ("plain", edits.goal1, {}),
                      "T1A0": ("target", edits.goal0, {}), "T1A1": ("target", edits.goal1, {})}
        doses = proto["full"]["doses"]
        for dose in doses:
            goal = self.dose("target", edits.target, dose, edits.offset)
            if goal is not None:
                self.table[f"target:{dose}"] = (f"target:{dose}", goal, {})
                self.table[f"arm:{dose}"] = ("plain", goal, {})
        if "distractor" in edits.bases:
            self.table["distractor"] = ("distractor", edits.goal0, {})
            found = edits.report["distractor"]
            for dose in doses:
                if self.dose("distractor", found["object"], dose, np.array(found["offset_m"])) is not None:
                    self.table[f"distractor:{dose}"] = (f"distractor:{dose}", edits.goal0, {})
        for key in self.surfaces:
            for dose in (1.0, *doses):
                look = edits.look(key, min(dose * strengths[key], proto["full"]["largest_strength"]))
                self.table[key if dose == 1.0 else f"{key}:{dose}"] = ("plain", edits.goal0, look)

    def dose(self, kind, name, dose, offset):
        """Really move an object by a share of the usual shift -> where a reach to the target would then end."""
        base, report = self.edits.moved(name, dose * offset)
        if base is None:
            self.missing[f"{kind}:{dose}"] = report
            return None
        self.edits.bases[f"{kind}:{dose}"] = base
        self.scene.load(base.after)
        return hover(self.scene, self.edits.protocol, self.edits.target)

    def render(self, arrays):
        """Render every clip -> {name: the arm's path}. Clips of the same start and goal come from one run."""
        proto, scene, form = self.edits.protocol, self.scene, proto_form(self.edits.protocol, self.model)
        (resolution, steps), limits, paths, groups = FORMATS[form], proto["reach"]["approach_limits"], {}, {}
        for name, (base, goal, look) in self.table.items():
            groups.setdefault((base, tuple(goal)), {})[name] = look
        for (base, goal), looks in groups.items():
            run = scene.reach(self.edits.bases[base], np.array(goal), self.edits.controller,
                              {name: (look, resolution) for name, look in looks.items()}, steps)
            for name in looks:
                if not valid_reach(run, limits):
                    self.missing[name] = {key: run[key] for key in ("goal_error_m", "contacts", "object_motion_m")}
                    continue
                put(arrays, f"future:{name}", form, run["frames"][name])
                paths[name] = run["eef"]
        if self.model == "openwam":  # the same reach at other speeds
            every = tuple(range(0, steps[-1] + 1, 2))
            run = scene.reach(self.edits.bases["plain"], self.edits.goal0, self.edits.controller,
                              {"plain": ({}, resolution)}, every)
            for name, chosen in slowed(proto).items():
                frames = {camera: value[[every.index(s) for s in chosen]]
                          for camera, value in run["frames"]["plain"].items()}
                put(arrays, f"future:{name}", form, frames)
                paths[name] = run["eef"][[min(max(s, 0), steps[-1]) for s in timed(name, steps[-1])]]
        return paths


def timed(name, last):
    """The step of the normal path that a re-timed clip shows at each control step."""
    rule = {"early": lambda s: min(2 * s, last), "late": lambda s: max(0, 2 * s - last), "slow": lambda s: s // 2}
    return [rule[name](s) for s in range(last + 1)]


def proto_form(proto, model):
    return proto["full"]["forms"][model]


def cells_pack(proto, tasks, name, path, model):
    task_id, state = parse(name)
    scene = open_scene(proto, tasks, task_id, state)
    try:
        strengths = strengths_of(model, task_id)
        edits = Edits(proto, scene, task_id, state)
        limits, report = proto["limits"], edits.report
        meta = {"unit": name, "task": task_id, "state": state, "model": model, "instruction": scene.instruction,
                "strengths": strengths, "valid": False}
        edits.again(proto["full"]["starts"][name])
        distractor = report.get("distractor")
        futures, arrays = Futures(proto, edits, model, strengths), {}
        paths = futures.render(arrays)
        ends = {key: value[-1] for key, value in paths.items()}
        absent = [key for key in ("T0A0", "T0A1", "T1A0", "T1A1") if key not in paths]
        if absent:
            return save(path, {}, {**meta, "skipped": f"scripted reach not valid: {absent}", "report": report})

        # The arm goes where it should
        apart = {"arm": np.linalg.norm((ends["T0A1"] - ends["T0A0"])[:2]),
                 "target": np.linalg.norm(ends["T1A0"] - ends["T0A0"]),
                 "both": np.linalg.norm((ends["T1A1"] - ends["T0A0"])[:2])}
        report["end_point_shift_m"] = apart
        low, high = limits["moved_target_m"]
        if not (low <= apart["arm"] <= high and low <= apart["both"] <= high):
            edits.problem("the arm's end point does not move 2.5-3.5 cm with the target")
        if apart["target"] > limits["unmoved_target_m"]:
            edits.problem("the arm's end point moves although only the target did")
        for key in [k for k in paths if k.startswith("distractor")]:
            if np.abs(paths[key] - paths["T0A0"]).max() > limits["unmoved_target_m"]:
                edits.problem(f"{key}: the scripted reach changes")

        # What the policy sees at the start
        lives = {"plain": ("plain", {}), "target": ("target", {}),
                 **{key: ("plain", edits.look(key, strengths[key])) for key in futures.surfaces}}
        if "distractor" in paths:
            lives["distractor"] = ("distractor", {})
        form = proto_form(proto, model)
        proprio = {}
        for key, (base, look) in lives.items():
            got, proprio[key] = scene.observe(edits.bases[base], {"live": (look, FORMATS[form][0])})
            put(arrays, f"live:{key}", form, got["live"])
        same_robot = max(float(np.abs(value - proprio["plain"][k]).max()) for p in proprio.values() for k, value in
                         p.items())
        report["robot_state_difference"] = same_robot
        if same_robot > 1e-4:
            edits.problem("the robot is not in the same place in every version of the start")

        # Each edit touches only what it should, and can be seen
        report["pixels"], hidden = {}, []
        for key in ("table", "wall"):
            check = surface_check(scene, edits.bases["plain"], edits.look(key, strengths[key]), proto["surfaces"][key])
            report["pixels"][key] = check
            if sum(c["outside"] for c in check.values()) > proto["visibility"]["stray_pixels"]:
                edits.problem(f"tinting the {key} changes pixels elsewhere")
            if check["agentview"]["changed"] < 0.02:
                hidden.append(key)
        for key, obj in (("target", edits.target), ("distractor", distractor and distractor["object"])):
            if obj is None or key not in lives:
                continue
            check = object_check(scene, edits.bases["plain"], edits.bases[key], obj)
            report["pixels"][key] = check
            if check["agentview"]["changed"] < proto["visibility"]["changed_pixels"]:
                hidden.append(key)
            if sum(c["outside"] for c in check.values()) > proto["visibility"]["stray_pixels"]:
                edits.problem(f"moving the {key} changes pixels elsewhere")
        for key, value in paths.items():
            arrays[f"script:{key}/eef"] = value
        meta.update(valid="target" not in hidden, report=report, hidden=hidden, missing=futures.missing,
                    lives=sorted(lives), futures=sorted(paths), bases={key: base for key, (base, _) in lives.items()},
                    offsets={"target": edits.offset, "distractor": distractor and distractor["offset_m"]},
                    side=edits.side * edits.sign)
        if not meta["valid"]:
            meta["skipped"] = "moving the target can hardly be seen"
        return save(path, arrays, meta)
    finally:
        scene.close()


# --- grasps ----------------------------------------------------------------------------------------------------------
GRASPS = ("beside_deep", "beside_shallow", "opposite_deep", "opposite_shallow")
START_ABOVE_RIM, LIFT = 0.035, 0.06  # metres: grip site above the rim at the start, and how far the mug is lifted
CLOSING_STEPS = 10  # the fingers need about this long to close from fully open onto the wall of a mug


class RimGrasp:
    """A mug grasp short enough to fit into one chunk: over to the rim, down, close, lift. Where and how the rim is
    taken (side, depth, closing direction) comes from Jiwon's PickPlace. His own approach first rises above every
    object in the scene and only comes down once the wrist is fully turned, which takes longer than a chunk."""

    def __init__(self, scene, target, grasp):
        other = next(name for name in scene.inner.objects_dict if name != target)
        self.scene, self.script = scene, PickPlace(scene.env, ("on", target, other), grasp)  # the goal is not used
        self.site, self.closed, self.height, self.point = scene.inner.robots[0].eef_site_id, 0, None, None

    def pose(self):
        data = self.scene.sim.data
        return data.site_xpos[self.site].copy(), data.site_xmat[self.site].reshape(3, 3).copy()

    def command(self, step=None, observed=None):
        eef, frame = self.pose()
        if self.height is None:
            self.height = eef[2]
        if not self.closed:
            self.point, self.axis, _ = self.script.grasp(frame)
        off = self.point - eef
        if self.closed or (np.linalg.norm(off[:2]) < 0.008 and abs(off[2]) < 0.006):
            self.closed += 1
        target = self.point if self.closed or np.linalg.norm(off[:2]) < 0.012 else np.r_[self.point[:2], self.height]
        if self.closed > CLOSING_STEPS:
            target = self.point + [0.0, 0.0, LIFT]
        move = capped((target - eef) / POSITION_SCALE, POSITION_CAP)
        return np.r_[move, self.script.turn(frame, self.axis), 1.0 if self.closed else -1.0]


def above_mug(scene, target, saved, steps=60):
    """From a saved state to where the grasp clips start: over the middle of the mug, just above its rim, the wrist
    halfway between the two grasp sides, so that neither side is nearer -> Base."""
    scene.load(saved)
    middle_of_rim = mug_geometry(scene, target)["middle"]  # not the body's origin, which sits off the cup's axis
    beside, opposite = RimGrasp(scene, target, "beside_deep"), RimGrasp(scene, target, "opposite_deep")
    for _ in range(steps):
        eef, frame = beside.pose()
        (_, first, _), (_, second, _) = beside.script.grasp(frame), opposite.script.grasp(frame)
        middle = horizontal(first + (second if first @ second > 0 else -second))
        top = beside.script.corners(target)[:, 2].max()
        wanted = np.r_[middle_of_rim, top + START_ABOVE_RIM]
        before = scene.save()
        scene.step(np.r_[capped((wanted - eef) / POSITION_SCALE, POSITION_CAP), beside.script.turn(frame, middle),
                         -1.0])
    return Base(before, scene.save())


def grasp_commands(scene, target, grasp):
    """The scripted grasp for Scene.run. It reads the simulator, so it is built at the first command."""
    made = []

    def command(step, observed):
        if not made:
            made.append(RimGrasp(scene, target, grasp))
        return made[0].command()

    return command


def mug_geometry(scene, target):
    """Where the mug is, for reading a grasp's side and depth: the middle and height of its rim, its radius, and the
    direction of its handle (as PickPlace.rim works them out)."""
    script = PickPlace(scene.env, ("on", target, target), "beside_deep")
    position, matrix = script.pose(target)
    centres = np.array([(script.data.geom_xpos[g] - position) @ matrix for g in script.geoms[target]])
    tops = np.array([script.box(g)[:, 2].max() for g in script.geoms[target]])
    wall = tops > tops.max() - 0.004
    axis = centres[wall, :2].mean(0)
    distance = np.linalg.norm(centres[:, :2] - axis, axis=1)
    radius = distance[wall].mean()
    handle = horizontal(matrix @ np.r_[centres[distance > radius + 0.008, :2].mean(0) - axis, 0.0])
    middle = position + matrix @ np.r_[axis, 0.0]
    return {"middle": middle[:2].tolist(), "top": float(tops.max()), "radius": float(radius),
            "handle": handle[:2].tolist()}


def grasp_pack(proto, tasks, name, path):
    task_id, state = parse(name)
    scene = open_scene(proto, tasks, task_id, state)
    try:
        edits, arrays = Edits(proto, scene, task_id, state), {}
        target, others = edits.target, [i for i, n in enumerate(scene.objects) if n != edits.target]
        own = scene.objects.index(target)
        meta = {"unit": name, "task": task_id, "state": state, "target": target, "valid": True, "problems": [],
                "scripts": {}, "geometry": {}, "lives": []}
        bases = {"plain": edits.bases["plain"], "turned": edits.moved(target, np.zeros(2), np.pi)[0]}
        above = {key: above_mug(scene, target, base.after) for key, base in bases.items() if base is not None}
        for key, base in above.items():
            meta["lives"].append(key)
            got, _ = scene.observe(base, {form: ({}, resolution) for form, (resolution, _) in FORMATS.items()})
            for form in FORMATS:
                put(arrays, f"live:{key}", form, got[form])
            scene.load(base.after)
            meta["geometry"][key] = mug_geometry(scene, target)
        for grasp in GRASPS:
            for form, (resolution, steps) in FORMATS.items():
                run = scene.run(above["plain"], grasp_commands(scene, target, grasp), {"plain": ({}, resolution)}, steps)
                put(arrays, f"future:{grasp}", form, run["frames"]["plain"])
            moved = run["objects"][-1] - run["objects"][0]
            held = RimGrasp(scene, target, grasp).script.holding(target)
            closes = np.flatnonzero(run["commands"][:, 6] > 0)
            meta["scripts"][grasp] = {"closes_at": int(closes[0]) + 1 if len(closes) else None, "held": bool(held),
                                      "lift_m": float(moved[own, 2]),
                                      "others_moved_m": float(np.linalg.norm(moved[others], axis=1).max())}
            row = meta["scripts"][grasp]
            if not held or row["lift_m"] < 0.015 or row["others_moved_m"] > 0.005:
                meta["problems"].append(f"{grasp}: the scripted grasp fails ({row})")
            arrays[f"script:{grasp}/eef"], arrays[f"script:{grasp}/commands"] = run["eef"], run["commands"]
        meta["valid"] = not meta["problems"]
        return save(path, arrays, meta)
    finally:
        scene.close()


def picture(path, target):
    """One picture per pack for looking at: every live view, and the first, middle and last frame of every clip."""
    import cv2

    with np.load(path, allow_pickle=False) as data:
        keys = [key for key in data.files if key.endswith("/agentview")]
        rows = []
        for key in sorted(keys, key=lambda k: (not k.startswith("live"), k)):
            both = [np.atleast_1d(data[key.replace("agentview", camera)])[..., ::-1, ::-1, :] for camera in CAMERAS]
            if both[0].ndim == 4:
                pick = [0, len(both[0]) // 2, len(both[0]) - 1]
                row = np.concatenate([np.concatenate([camera[i] for camera in both], 1) for i in pick], 1)
            else:
                row = np.concatenate([*both, np.zeros_like(np.concatenate(both * 2, 1))], 1)
            row = cv2.resize(row, (768, 128), interpolation=cv2.INTER_AREA)
            cv2.putText(row, key.rsplit("/", 1)[0], (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
            rows.append(row)
        if rows:
            cv2.imwrite(str(target), np.concatenate(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
