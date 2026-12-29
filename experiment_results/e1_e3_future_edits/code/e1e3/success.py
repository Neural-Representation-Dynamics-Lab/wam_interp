"""Success rates when the future is replaced at every call of a full episode.

The base future is a render of the policy's own plan: at every call the policy first plans with its own future, its
whole chunk is run in the simulator from the current state and rendered, the state is put back, and the policy plans
again with that clip. It acts on the second plan. Every other condition changes one thing in the clip:
  unedited     nothing
  arm          the arm's path drifts 3 cm to one side (a control: how much does a harmful edit of this size cost?)
  table, wall  the surface is tinted
  distractor   an object the task never uses is drawn 3 cm away from its place
  table_both   the table is tinted in the clip and in the real scene

    python -m e1e3.success --model fastwam
"""
import argparse
import json
import os
import time

import numpy as np

from .clips import strengths_of
from .closedloop import episode, episode_seed, small
from .common import WORK, protocol, work_through, write_json, write_npz
from .models import LingBotStream, load, rms
from .pick_place import POSITION_SCALE
from .scenes import FORMATS, tasks_of
from .sim import CAMERAS, Scene

WITH_DISTRACTOR = (0, 1, 4, 6, 7)  # the tasks that have one in the one-chunk tests
TINTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)  # looked at in every scene: a bright table shows only strong ones


def shifted(scene, commands, offset, ramp):
    """The commands that take the arm along the same path, moved sideways: the shift grows over the first ``ramp`` steps
    as smoothly as the scripted reaches start. Each command is aimed again from where the arm really is."""
    site, data = scene.inner.robots[0].eef_site_id, lambda: scene.sim.data
    here = lambda: data().site_xpos[site].copy()
    start, path = scene.save(), []
    for command in commands:
        path.append(here())
        scene.step(command)
    scene.load(start)
    out = []
    for i, command in enumerate(commands):
        part = min((i + 1) / ramp, 1.0)
        part = part * part * (3 - 2 * part)
        new = np.array(command, np.float64)
        new[:3] += (path[i] + part * np.r_[offset, 0.0] - here()) / POSITION_SCALE
        out.append(new)
        scene.step(new)
    scene.load(start)
    return np.stack(out)


class PlanFuture:
    """The future of one episode: a render of the policy's own plan at every call, with one thing changed."""

    def __init__(self, *, look=None, offset=None, ramp=16, replan=10, measure=False, execute="shown"):
        self.look, self.offset, self.ramp, self.replan = look or {}, offset, ramp, replan
        self.measure, self.execute = measure, execute
        self.own, self.shown, self.sizes, self.seconds = [], [], None, []
        self.stream, self.frames = None, []  # LingBot-VA: the episode so far as it looks in the edited scene

    def clip(self, policy, scene, commands, zero, seed, look, offset):
        """Run a plan from the current state, render it, and put the state back -> the clip [1 + n, H, W, 3]."""
        size, steps = FORMATS[policy.form]
        steps = [s for s in steps if 0 < s <= len(commands)]
        start, frames = scene.save(), []
        spoil = (lambda images, seed: images) if look.get("normal") else scene.spoil  # the normal look has no sensor noise
        if offset is not None:
            commands = shifted(scene, commands, offset, self.ramp)
        shoot = lambda: frames.append(scene.shots({"x": (look, size)})["x"])
        for i, command in enumerate(commands, 1):
            scene.step(command, shoot if i in steps else None)
        scene.load(start)
        frames = [zero, *[spoil(f, seed + 104729 * (k + 1)) for k, f in enumerate(frames)]]
        return {camera: np.stack([f[camera] for f in frames]) for camera in CAMERAS}

    def saw(self, images):
        self.frames.append(images)

    def encode(self, policy, clip, call):
        """The clip as the model reads it. For LingBot-VA it continues the episode so far, as it looks in the edited
        scene; its first chunk also holds the latent of the first frame, later chunks only what follows the present."""
        import torch

        if policy.name != "lingbot_va":
            return policy.encode(clip)
        frames = policy.tensors(clip)
        if call == 0:
            stream = self.stream = LingBotStream(policy)
            return torch.cat([stream.follow(frames[:1]), stream.ahead(frames[1:])], 2)
        self.stream.follow(policy.tensors({c: np.stack([f[c] for f in self.frames]) for c in CAMERAS}))
        return self.stream.ahead(frames[1:])

    def decide(self, policy, scene, seen, zero, seed, call):
        """The commands of this call, planned with the edited render of the policy's own plan."""
        extra = {"chunk": call, "video_seed": seed} if policy.name == "lingbot_va" else {}
        prepared = seen if policy.name == "lingbot_va" else policy.observe(seen.cameras, seen.state, seen.instruction)
        own = policy.run(prepared, seed, **extra)
        if self.execute == "putback":  # a check: this must give the normal episode
            shown = policy.run(prepared, seed, future=own.used, **extra)
        else:
            tick = time.perf_counter()
            if call == 0 and self.measure:  # how large is the edit for the model?
                plain = self.encode(policy, self.clip(policy, scene, own.commands, seen.cameras, seed, {}, None), call)
            video = self.encode(policy, self.clip(policy, scene, own.commands, zero, seed, self.look, self.offset), call)
            self.seconds.append(time.perf_counter() - tick)
            self.sizes = rms(video, plain) if call == 0 and self.measure else self.sizes
            shown = policy.run(prepared, seed, future=video, **extra)
        self.frames = []
        self.own.append(own.commands[:self.replan])
        self.shown.append(shown.commands[:self.replan])
        if self.execute == "own":  # another check: rendering and showing a clip must leave no trace
            return policy.run(prepared, seed, **extra).commands  # once more, so that LingBot-VA records what it does
        return shown.commands

    def kept(self):
        fill = lambda rows: np.stack([np.concatenate([r, np.full((self.replan - len(r), 7), np.nan)]) for r in rows])
        return {"own": fill(self.own), "shown": fill(self.shown)} if self.own else {}

    def report(self):
        gap = [float(np.abs(a - b)[:, :6].mean()) for a, b in zip(self.own, self.shown)]
        return {"latent_change": self.sizes, "action_change": gap, "clip_seconds": float(np.sum(self.seconds))}


# --- which episodes ---------------------------------------------------------------------------------------------------
def variants(proto):
    """The LIBERO-Plus variants of the protocol: {name: (task, initial states)}. Their numbers and names are frozen."""
    from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
    from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark, initial_states_for_variant

    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    out = {}
    for key, row in proto["full"]["variants"].items():
        task = suite.get_task(int(key))
        if task.name != row["name"]:
            raise RuntimeError(f"LIBERO-Plus variant {key} is {task.name}, expected {row['name']}")
        out[key] = (task, lambda index=int(key): initial_states_for_variant(suite, index))
    return out


def episodes_of(proto, model):
    """[(name, condition, episode)] in the order they run: every condition of an episode close together, so that an
    early stop still leaves complete comparisons."""
    full = proto["full"]["success"][model]
    out = []
    for row in proto["full"]["success_episodes"][model]:
        for condition in full["conditions"]:
            if condition != "distractor" or row["task"] in WITH_DISTRACTOR:
                out.append((f"{condition}/{row['name']}", condition, row))
    return out


def open_episode(proto, tasks, plus, row, model):
    """The scene of an episode and its seed, set up as the repository's runner does."""
    from .closedloop import SETTINGS

    seed0 = episode_seed(row["seed"], row["index"], 0)
    seed = episode_seed(row["seed"], row["index"], row["trial"])
    if "variant" in row:
        task, states = plus[str(row["variant"])]
        state = states()[0]
    else:
        task, state = tasks[row["index"]][0], tasks[row["index"]][1][row["trial"]]
    return Scene(task, state, warmup=SETTINGS[model]["wait"], seed=seed0, episode_seed=seed), seed


def sideways(scene):
    """The horizontal direction across the line from the arm to the first object it has to take."""
    name = next(n for n in scene.inner.obj_of_interest if n in scene.inner.objects_dict)
    along = (scene.position(name) - scene.eef())[:2]
    along = along / np.linalg.norm(along)
    return np.array([-along[1], along[0]])


# --- a look at every scene, on the CPU, before any model runs ----------------------------------------------------------
def scene_name(row):
    return f"v{row['variant']}" if "variant" in row else row["name"]


def note_of(row):
    """What look_over wrote down about the scene of an episode."""
    return json.loads((WORK / "scenes" / "success" / f"{scene_name(row)}.json").read_text())


def scenes_of(proto):
    """{name: one of its episodes} for all scenes of this stage."""
    rows = [row for rows in proto["full"]["success_episodes"].values() for row in rows]
    return {scene_name(row): row for row in reversed(rows)}


def surface_names(proto, scene, key):
    """The materials of the table or the walls in this scene. A LIBERO-Plus scene with another table or wall may call
    them differently; then the materials of the parts that the arena itself calls table, wall or floor are taken."""
    import mujoco

    known = [name for name in proto["surfaces"][key] if scene.material_ids([name])]
    if known:
        return known
    model, found = scene.model._model, []
    name = lambda kind, i: mujoco.mj_id2name(model, kind, int(i)) or ""
    for geom in range(model.ngeom):
        body = name(mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom])
        own = name(mujoco.mjtObj.mjOBJ_GEOM, geom)
        table = own == "table_visual" or body in ("table", "living_room_table", "living_room_table_col", "study_table")
        wall = own.startswith("wall_") or own == "floor"
        if model.geom_matid[geom] >= 0 and (table if key == "table" else wall):
            found.append(name(mujoco.mjtObj.mjOBJ_MATERIAL, model.geom_matid[geom]))
    return sorted(set(found))


def pick_distractor(proto, scene):
    """An object the task never uses, at least ~10 cm from every object it does use, that can be moved 3 cm; the one
    that covers most of the front camera. (name, offset) or None."""
    rule, limits, saved = proto["properties"]["distractor"], proto["limits"], scene.warm.after
    scene.load(saved)
    ids = scene.geom_ids(256, "agentview")
    where = dict(zip(scene.objects, scene.object_positions()))
    used = [n for n in scene.inner.obj_of_interest if n in where]
    side = sideways(scene)
    free = []
    for name in scene.inner.objects_dict:
        seen = float(np.isin(ids, scene.object_geoms(name)).mean())
        near = min(np.linalg.norm(where[name][:2] - where[n][:2]) for n in used)
        if name not in used and near >= rule["min_clearance_m"] and seen >= proto["visibility"]["changed_pixels"]:
            free.append((seen, name))
    for _, name in sorted(free, reverse=True):
        for direction in (side, -side, side[::-1] * [1, -1], side[::-1] * [-1, 1]):
            offset = rule["shift_m"] * direction
            _, report = scene.settled(saved, proto["settle_steps"], name, offset)
            if (report["drift_m"] <= limits["drift_m"] and report["others_moved_m"] <= limits["others_moved_m"]
                    and report["tilt_deg"] <= limits["tilt_deg"]):
                return name, offset.tolist()
    return None


def look_over(proto, tasks, plus, row, path):
    """What can be edited in a scene: the materials of its table and walls and how much of the picture a tint changes,
    and its distractor."""
    model = next(m for m, rows in proto["full"]["success_episodes"].items() if row in rows)
    scene, _ = open_episode(proto, tasks, plus, row, model)
    try:
        out = {"name": scene_name(row), "task": row["task"], "instruction": scene.instruction, "surfaces": {}}
        if scene.solved():
            raise RuntimeError("The task is solved before it starts")
        for key in ("table", "wall"):
            names = surface_names(proto, scene, key)
            tints = {s: ({"tint": (names, s)}, 256) for s in TINTS} if names else {}
            got, _ = scene.observe(scene.warm, {"plain": ({}, 256), **tints})
            changed = [[s, float((got["plain"]["agentview"] != got[s]["agentview"]).any(-1).mean())] for s in tints]
            out["surfaces"][key] = {"materials": names, "changed": changed}
        if row["task"] in WITH_DISTRACTOR:
            out["distractor"] = pick_distractor(proto, scene)
        write_json(path, out)
    finally:
        scene.close()


def seen_share(found, key, strength):
    """Share of the front camera's pixels that a tint of this strength changes in a scene."""
    rows = found["surfaces"][key]["changed"]
    return float(np.interp(strength, *zip(*rows))) if rows else 0.0


def options(proto, scene, condition, row, model):
    """(look of the real scene, look of the clip, sideways drift of the arm in the clip), or a text: why this condition
    does not apply to this scene."""
    strengths, found = strengths_of(model, row["task"]), note_of(row)
    tint = lambda key: {"tint": (found["surfaces"][key]["materials"], strengths[key])}
    surface = {"table_both": "table"}.get(condition, condition)
    if surface in found["surfaces"] and seen_share(found, surface, strengths[surface]) < 0.02:
        return f"tinting the {surface} can hardly be seen in this scene"
    if condition == "distractor" and not found.get("distractor"):
        return "no distractor in this scene"
    if condition == "unedited":
        return {}, {}, None
    if condition == "arm":
        return {}, {}, row["side"] * proto["properties"]["arm"]["shift_m"] * sideways(scene)
    if condition in ("table", "wall"):
        return {}, tint(condition), None
    if condition == "table_both":
        return tint("table"), tint("table"), None
    if condition == "distractor":
        return {}, {"shift": tuple(found["distractor"])}, None
    raise ValueError(condition)


def run_episode(policy, proto, tasks, plus, name, condition, row, folder, limit=None):
    began, note = time.perf_counter(), note_of(row)
    skip = lambda why: write_json(folder / f"{name}.json", {"model": policy.name, "condition": condition,
                                                            "episode": row, "skipped": why})
    if "error" in note:  # run.sh forgets this when it is started again, so the scene gets another chance
        skip(f"the scene cannot be opened: {note['error']}")
        return
    scene, seed = open_episode(proto, tasks, plus, row, policy.name)
    try:
        choice = options(proto, scene, condition, row, policy.name)
        if isinstance(choice, str):
            skip(choice)
            return
        live, look, offset = choice
        replan = 16 if policy.name == "lingbot_va" else 10
        future = PlanFuture(look=look, offset=offset, ramp=proto["reach"]["controller"]["ramp_steps"], replan=replan,
                            measure=not live and (bool(look) or offset is not None))
        summary, arrays = episode(policy, scene, scene.warm, seed, look=live, future=future, limit=limit)
        summary.update({"model": policy.name, "condition": condition, "episode": row,
                        "drift_m": None if offset is None else offset.tolist(),
                        "total_seconds": time.perf_counter() - began})
        write_npz(folder / f"{name}.npz", small(arrays))
        write_json(folder / f"{name}.json", summary)
        print(f"{policy.name} {name}: {'solved' if summary['success'] else 'not solved'} in {summary['steps']} steps, "
              f"{summary['total_seconds']:.0f} s", flush=True)
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=("fastwam", "lingbot_va"))
    parser.add_argument("--max-steps", type=int, default=40 if os.environ.get("E1E3_TINY") else None)
    args = parser.parse_args()
    proto, folder = protocol(), WORK / "results" / "success" / args.model
    units = [(name, (condition, row)) for name, condition, row in episodes_of(proto, args.model)]
    if all((folder / f"{n}.json").exists() for n, _ in units):
        print("nothing left to do")
        return
    tasks, plus = tasks_of(proto), variants(proto)
    policy = load(args.model, WORK / "weights")
    failed = work_through(units, lambda n: folder / f"{n}.json", lambda n, unit: run_episode(
        policy, proto, tasks, plus, n, *unit, folder, args.max_steps))
    if failed:
        raise SystemExit(f"{len(failed)} episodes failed: {failed[:20]}")


if __name__ == "__main__":
    main()
