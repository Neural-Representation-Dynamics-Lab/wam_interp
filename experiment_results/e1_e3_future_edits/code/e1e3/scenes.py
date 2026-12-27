"""Builds what the models are shown at each start and checks it, on the CPU, before any model runs.

Two kinds of pack, one file per start:
  follow   E7's pair of scripted reaches (to the task's object and to another one), for the gate on known results
  edits    the target, distractor, colour and light edits, each checked for touching nothing but its own object or
           surface, for being visible, and for leaving the physics alone
"""
import json

import numpy as np

from .common import plain, write_npz
from .sim import CAMERAS, Scene, original_tasks

WAM_STEPS = tuple(range(0, 33, 4))  # Fast-WAM and OpenWAM: nine video frames over 32 steps, 256 px cameras
LINGBOT_STEPS = tuple(range(29))  # LingBot-VA: a frame per step over its first two chunks (12 + 16), 128 px cameras
FORMATS = {"256": (256, WAM_STEPS), "128": (128, LINGBOT_STEPS)}


def unit(task, state):
    return f"t{task}_s{state}"


def parse(name):
    task, state = name[1:].split("_s")
    return int(task), int(state)


def clips(scene, base, goal, controller, looks):
    """One scripted reach, rendered under each look in both formats -> (run, {look: {format: {camera: frames}}})."""
    out, run = {name: {} for name in looks}, None
    for form, (resolution, steps) in FORMATS.items():
        wanted = {name: (look, resolution) for name, look in looks.items()}
        again = scene.reach(base, goal, controller, wanted, steps)
        if run is not None and not np.array_equal(run["eef"], again["eef"]):
            raise RuntimeError("The scripted reach is not reproducible")
        for name in looks:
            out[name][form] = again["frames"][name]
        run = again
    return run, out


def live(scene, base, look=None):
    """What the policy observes at a base: {format: {camera: image}} and proprioception."""
    got, state = scene.observe(base, {form: (look or {}, resolution) for form, (resolution, _) in FORMATS.items()})
    return got, state


def flat(prefix, frames):
    return {f"{prefix}/{form}/{camera}": value for form, cameras in frames.items() for camera, value in cameras.items()}


def valid_reach(run, limits):
    """E1's limits: at the goal, no contact, nothing pushed."""
    return bool(run["goal_error_m"] <= limits["endpoint_goal_error_m"] and run["contacts"] == 0
                and run["object_motion_m"] <= limits["maximum_object_translation_m"])


def hover(scene, protocol, name):
    goal = scene.position(name)
    goal[2] += protocol["reach"]["hover_above_object_center_m"]
    return goal


def follow_pack(protocol, tasks, name, path):
    task_id, state = parse(name)
    pair = protocol["pairs"][str(task_id)]
    labels, limits = list(pair), protocol["reach"]["approach_limits"]
    scene = Scene(tasks[task_id][0], tasks[task_id][1][state], warmup=protocol["warmup_steps"])
    try:
        arrays, meta = {}, {"unit": name, "task": task_id, "state": state, "labels": labels, "valid": True,
                            "instruction": scene.instruction, "reach": {}}
        got, proprio = live(scene, scene.warm)
        arrays.update(flat("live", got))
        arrays.update({f"proprio/{key}": value for key, value in proprio.items()})
        scene.load(scene.warm.after)
        goals = {label: hover(scene, protocol, pair[label]) for label in labels}
        axis = (goals[labels[1]] - goals[labels[0]])[:2]
        meta["object_separation_m"] = float(np.linalg.norm(axis))
        axis = axis / np.linalg.norm(axis)
        ends = {}
        for label in labels:
            run, shown = clips(scene, scene.warm, goals[label], protocol["reach"]["controller"], {"plain": {}})
            other = next(x for x in labels if x != label)
            margin = (np.linalg.norm(run["eef"][-1, :2] - goals[other][:2])
                      - np.linalg.norm(run["eef"][-1, :2] - goals[label][:2]))
            ok = valid_reach(run, limits) and margin >= limits["target_margin_m"]
            meta["reach"][label] = {"goal_error_m": run["goal_error_m"], "contacts": run["contacts"],
                                    "object_motion_m": run["object_motion_m"], "margin_m": float(margin), "valid": ok}
            meta["valid"] = meta["valid"] and ok
            arrays.update(flat(label, shown["plain"]))
            arrays[f"{label}/eef"] = run["eef"]
            ends[label] = (run["eef"][:, :2] - run["eef"][0, :2]) @ axis
            for camera in CAMERAS:
                if not np.array_equal(shown["plain"]["256"][camera][0], got["256"][camera]):
                    raise RuntimeError("The clip does not start at the policy's observation")
        arrays["axis"], arrays["scripted_separation_m"] = axis, ends[labels[1]] - ends[labels[0]]
        write_npz(path, {**arrays, "meta": np.array(json.dumps(meta, default=plain))})
        return meta
    finally:
        scene.close()


# --- edits -----------------------------------------------------------------------------------------------------------
def mask_of(ids, geoms):
    """Pixels any part of which shows one of the geoms (ids with subpixels in the last axis)."""
    return np.isin(ids, geoms).any(-1)


def visible_ids(scene, resolution, camera):
    """Geom ids of what each pixel shows, directly and through glass: [H, W, subpixels]."""
    return np.concatenate([scene.geom_ids(resolution, camera, scale=4, through_glass=x) for x in (False, True)], -1)


def grow(mask, pixels=1):
    out = mask.copy()
    for _ in range(pixels):
        wide = out.copy()
        wide[1:] |= out[:-1]
        wide[:-1] |= out[1:]
        wide[:, 1:] |= out[:, :-1]
        wide[:, :-1] |= out[:, 1:]
        out = wide
    return out


def surface_check(scene, base, look, names, resolution=256):
    """Changed pixels of a colour edit at a base, inside and outside its own surface."""
    out = {}
    for camera in CAMERAS:
        seen = {}

        def shoot():
            seen["plain"] = scene.images(resolution)[camera]
            seen["ids"] = visible_ids(scene, resolution, camera)
            with scene.look(**look):
                seen["edited"] = scene.images(resolution)[camera]

        scene.load(base.before)
        scene.step(np.array([0, 0, 0, 0, 0, 0, -1.0]), shoot)
        changed = (seen["plain"] != seen["edited"]).any(-1)
        own = mask_of(seen["ids"], scene.material_geoms(names))
        out[camera] = {"changed": float(changed.mean()), "surface": float(own.mean()),
                       "outside": int((changed & ~grow(own)).sum()),
                       "mean_change": float(np.abs(seen["plain"].astype(int) - seen["edited"]).mean())}
    return out


def object_check(scene, before, after, name, resolution=256):
    """Pixels that differ between two bases, near the moved object and elsewhere."""
    geoms, out = scene.object_geoms(name), {}
    seen = []
    for base in (before, after):
        got = {}

        def shoot():
            for camera in CAMERAS:
                got[camera] = (scene.images(resolution)[camera], visible_ids(scene, resolution, camera))

        scene.load(base.before)
        scene.step(np.array([0, 0, 0, 0, 0, 0, -1.0]), shoot)
        seen.append(got)
    for camera in CAMERAS:
        (a, ids_a), (b, ids_b) = seen[0][camera], seen[1][camera]
        changed = (a != b).any(-1)
        own = mask_of(ids_a, geoms) | mask_of(ids_b, geoms)
        out[camera] = {"changed": float(changed.mean()), "object_before": float(mask_of(ids_a, geoms).mean()),
                       "object_after": float(mask_of(ids_b, geoms).mean()), "outside": int((changed & ~grow(own)).sum())}
    return out


def tasks_of(protocol):
    return original_tasks(protocol["tasks"])


class Edits:
    """Everything E1/E3 changes at one start, with the checks that each change is clean.

    Bases (states the policy can start from): plain, target (really moved), distractor (really moved). All went
    through the same settling steps. Scripts: the reach with the target at its original or moved place (T0, T1) and
    the arm going to the original or moved place (A0, A1)."""

    def __init__(self, protocol, scene, task_id, state):
        self.protocol, self.scene, self.task_id, self.state = protocol, scene, task_id, state
        self.target = protocol["targets"][str(task_id)]
        self.controller, self.limits = protocol["reach"]["controller"], protocol["limits"]
        self.surfaces = protocol["surfaces"]
        self.bases, self.report = {}, {"problems": []}
        self.bases["plain"], settle = scene.settled(scene.warm.after, protocol["settle_steps"])
        if settle["drift_m"] > self.limits["others_moved_m"]:
            self.problem(f"objects drift by {1000 * settle['drift_m']:.1f} mm on their own")
        scene.load(self.bases["plain"].after)
        self.goal0 = hover(scene, protocol, self.target)
        start = scene.eef()
        along = (self.goal0 - start)[:2] / np.linalg.norm((self.goal0 - start)[:2])
        self.side = np.array([-along[1], along[0]])

    def problem(self, text):
        self.report["problems"].append(text)

    def moved(self, name, offset, turn=0.0):
        """Really move an object -> its base, or None if it is blocked, falls over or pushes something."""
        base, report = self.scene.settled(self.scene.warm.after, self.protocol["settle_steps"], name, offset, turn)
        wanted = np.linalg.norm(offset)
        got = np.array(report["moved_m"])
        clean = (report["drift_m"] <= self.limits["drift_m"] and report["tilt_deg"] <= self.limits["tilt_deg"]
                 and report["others_moved_m"] <= self.limits["others_moved_m"]
                 and np.linalg.norm(got[:2] - np.asarray(offset)) <= self.limits["drift_m"] and abs(got[2]) <= 0.005)
        return (base if clean else None), {**report, "wanted_m": float(wanted)}

    def reach(self, base, goal, looks=None):
        run, shown = (self.scene.reach(self.bases[base], goal, self.controller), None) if looks is None else \
            clips(self.scene, self.bases[base], goal, self.controller, looks)
        return run, shown, valid_reach(run, self.protocol["reach"]["approach_limits"])

    def move_target(self, shift=None):
        """Move the target sideways to the reach. The side alternates between starts and flips if it is blocked."""
        shift = self.protocol["properties"]["target"]["shift_m"] if shift is None else shift
        first = 1 if self.state % 2 else -1
        for sign in (first, -first):
            offset = shift * sign * self.side
            base, report = self.moved(self.target, offset)
            if base is None:
                continue
            self.bases["target"] = base
            self.scene.load(base.after)
            goal = hover(self.scene, self.protocol, self.target)
            runs = {"T0A0": self.reach("plain", self.goal0), "T0A1": self.reach("plain", goal),
                    "T1A0": self.reach("target", self.goal0), "T1A1": self.reach("target", goal)}
            if all(valid for _, _, valid in runs.values()):
                self.goal1, self.offset, self.sign = goal, offset, sign
                self.report["target"] = {"object": self.target, "sign": sign, "flipped": sign != first,
                                         "offset_m": offset.tolist(), **report}
                return {key: run for key, (run, _, _) in runs.items()}
        self.bases.pop("target", None)
        return None

    def again(self, row):
        """The moves that were found to work at this start (protocol.json, full.starts), without searching again."""
        self.sign = row["sign"]
        self.offset = self.protocol["properties"]["target"]["shift_m"] * self.sign * self.side
        moves = {"target": (self.target, self.offset)}
        if "distractor" in row:
            moves["distractor"] = (row["distractor"][0], np.array(row["distractor"][1]))
        for key, (name, offset) in moves.items():
            base, report = self.moved(name, offset)
            if base is None:
                raise RuntimeError(f"Moving the {key} ({name}) worked when the starts were chosen, but not here: {report}")
            self.bases[key] = base
            self.report[key] = {"object": name, "offset_m": offset.tolist(), **report}
        self.scene.load(self.bases["target"].after)
        self.goal1 = hover(self.scene, self.protocol, self.target)

    def move_distractor(self, route):
        """Move an object the task never uses, at least ~10 cm away from the arm's route; of those that can be moved,
        the one that covers most of the front camera. None if the scene has none."""
        rule, best = self.protocol["properties"]["distractor"], None
        used = set(self.scene.inner.obj_of_interest) | {self.target} | set(
            self.protocol["pairs"][str(self.task_id)].values())
        self.scene.load(self.bases["plain"].after)
        ids = self.scene.geom_ids(256, "agentview")
        positions = dict(zip(self.scene.objects, self.scene.object_positions()))
        for name in self.scene.objects:
            if name in used or name not in self.scene.inner.objects_dict:
                continue
            clearance = float(np.linalg.norm(route[:, :2] - positions[name][:2], axis=1).min())
            visible = float(np.isin(ids, self.scene.object_geoms(name)).mean())
            if clearance < rule["min_clearance_m"] or (best is not None and visible <= best["visible"]):
                continue
            first = 1 if self.state % 2 else -1
            for direction in (first * self.side, -first * self.side, self.side[::-1] * [1, -1], self.side[::-1] * [-1, 1]):
                base, report = self.moved(name, rule["shift_m"] * direction)
                if base is not None:
                    best = {"object": name, "clearance_m": clearance, "visible": visible, "base": base,
                            "offset_m": (rule["shift_m"] * direction).tolist(), **report}
                    break
        if best is None:
            return None
        self.bases["distractor"] = best.pop("base")
        self.report["distractor"] = best
        return best

    def look(self, name, strength):
        return {"light": strength} if name == "light" else {"tint": (self.surfaces[name], strength)}


def edits_pack(protocol, tasks, name, path, strengths=None):
    """Build and check all edits at one start; keep the clips and observations for the models."""
    strengths = strengths or {"table": 0.4, "wall": 0.4, "light": 0.4}
    task_id, state = parse(name)
    scene = Scene(tasks[task_id][0], tasks[task_id][1][state], warmup=protocol["warmup_steps"])
    try:
        edits = Edits(protocol, scene, task_id, state)
        limits, report = protocol["limits"], edits.report
        meta = {"unit": name, "task": task_id, "state": state, "instruction": scene.instruction,
                "strengths": strengths, "valid": False}
        runs = edits.move_target()
        if runs is None:
            meta.update(report=report, skipped="the target cannot be moved here, or a scripted reach fails")
            write_npz(path, {"meta": np.array(json.dumps(meta, default=plain))})
            return meta
        ends = {key: run["eef"][-1] for key, run in runs.items()}
        apart = {"arm": np.linalg.norm((ends["T0A1"] - ends["T0A0"])[:2]), "target": np.linalg.norm(ends["T1A0"] - ends["T0A0"]),
                 "both": np.linalg.norm((ends["T1A1"] - ends["T0A0"])[:2])}
        report["end_point_shift_m"] = {key: float(value) for key, value in apart.items()}
        low, high = limits["moved_target_m"]
        if not (low <= apart["arm"] <= high and low <= apart["both"] <= high):
            edits.problem("the arm's end point does not move 2.5-3.5 cm with the target")
        if apart["target"] > limits["unmoved_target_m"]:
            edits.problem("the arm's end point moves although only the target did")
        report["scripted_reach_m"] = float(np.linalg.norm(np.diff(runs["T0A0"]["eef"], axis=0), axis=1).sum())
        distractor = edits.move_distractor(runs["T0A0"]["eef"])

        # pictures
        looks = {"plain": {}, **{key: edits.look(key, value) for key, value in strengths.items()}}
        arrays, futures = {}, {}
        run, shown, _ = edits.reach("plain", edits.goal0, looks)
        futures.update({"T0A0": shown["plain"], **{key: shown[key] for key in strengths}})
        for key, base, goal in (("T0A1", "plain", edits.goal1), ("T1A0", "target", edits.goal0),
                                ("T1A1", "target", edits.goal1)):
            futures[key] = edits.reach(base, goal, {"plain": {}})[1]["plain"]
        if distractor is not None:
            moved, shown, valid = edits.reach("distractor", edits.goal0, {"plain": {}})
            futures["distractor"] = shown["plain"]
            shift = float(np.abs(moved["eef"] - run["eef"]).max())
            distractor["arm_moves_m"] = shift
            if not valid or shift > limits["unmoved_target_m"]:
                edits.problem("moving the distractor changes the scripted reach")
        lives = {"plain": ("plain", None), "target": ("target", None),
                 **{key: ("plain", edits.look(key, value)) for key, value in strengths.items()}}
        if distractor is not None:
            lives["distractor"] = ("distractor", None)
        for key, (base, look) in lives.items():
            got, proprio = live(scene, edits.bases[base], look)
            arrays.update(flat(f"live:{key}", got))
            arrays.update({f"proprio:{key}/{k}": v for k, v in proprio.items()})
        for key, frames in futures.items():
            arrays.update(flat(f"future:{key}", frames))
        for key, value in runs.items():
            arrays[f"script:{key}/eef"] = value["eef"]
        same_robot = max(float(np.abs(arrays[f"proprio:{key}/{k}"] - arrays[f"proprio:plain/{k}"]).max())
                         for key in lives for k in ("eef_position", "eef_quaternion", "gripper_position"))
        report["robot_state_difference"] = same_robot
        if same_robot > 1e-4:
            edits.problem("the robot is not in the same place in every version of the start")

        # does each edit touch only what it should, and can it be seen?
        report["pixels"] = {}
        for key in ("table", "wall"):
            names = protocol["surfaces"][key]
            check = surface_check(scene, edits.bases["plain"], edits.look(key, strengths[key]), names)
            report["pixels"][key] = check
            if sum(c["outside"] for c in check.values()) > protocol["visibility"]["stray_pixels"]:
                edits.problem(f"tinting the {key} changes pixels elsewhere")
            if check["agentview"]["changed"] < 0.02:
                edits.problem(f"the {key} tint is hardly visible")
        for key, obj in (("target", edits.target), ("distractor", distractor and distractor["object"])):
            if obj is None:
                continue
            check = object_check(scene, edits.bases["plain"], edits.bases[key], obj)
            report["pixels"][key] = check
            if check["agentview"]["changed"] < protocol["visibility"]["changed_pixels"]:
                edits.problem(f"moving the {key} is hardly visible")
            if sum(c["outside"] for c in check.values()) > protocol["visibility"]["stray_pixels"]:
                edits.problem(f"moving the {key} changes pixels elsewhere")
        meta.update(report=report, valid=True, lives=sorted(lives), futures=sorted(futures),
                    bases={key: base for key, (base, _) in lives.items()},
                    offsets={"target": edits.offset.tolist(),
                             "distractor": distractor and distractor["offset_m"]},
                    side=(edits.side * edits.sign).tolist())
        write_npz(path, {**arrays, "meta": np.array(json.dumps(meta, default=plain))})
        return meta
    finally:
        scene.close()


def sheet(path, target):
    """One picture per start: every live view and the first, middle and last frame of every future."""
    import cv2

    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if "futures" not in meta:
            return
        upright = lambda key, i=None: np.concatenate(
            [(data[f"{key}/256/{c}"] if i is None else data[f"{key}/256/{c}"][i])[::-1, ::-1] for c in CAMERAS], 1)
        rows = []
        for key in meta["futures"]:
            live_key = {"T0A0": "plain", "T0A1": "plain", "T1A0": "target", "T1A1": "target"}.get(key, key)
            rows.append(np.concatenate([upright(f"live:{live_key}")] + [upright(f"future:{key}", i) for i in (0, 4, 8)],
                                       1).copy())
            cv2.putText(rows[-1], f"{meta['unit']} live {live_key} | future {key}: frames 0, 4, 8", (6, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        picture = np.concatenate(rows)
    cv2.imwrite(str(target), picture[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
