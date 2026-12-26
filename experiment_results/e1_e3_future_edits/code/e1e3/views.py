"""Which part fails when the scene looks different? Full episodes on E7's 80 LIBERO-Plus variants that only change the look
of a scene (light, background, sensor noise, camera). The policy imagines a video and turns it into actions; each of the
two sides gets either the picture of the changed scene or that of the same moment in the scene's normal look:

  both_shifted         both see the changed scene: normal operation
  imagination_normal   the video is imagined from the normal view, the action side sees the changed scene
  action_normal        the video is imagined from the changed scene, the action side sees the normal view
  both_normal          both see the normal view: the ceiling

The model acts on its own imagined video in all four. On the light variants Fast-WAM gets two more, both with the changed
scene on both sides:

  decoded              its video is decoded to frames and encoded again
  matched              the same, with the colours of the frames matched to the frame it really sees

    python -m e1e3.views --model fastwam
"""
import argparse
import json
import os
import time

import numpy as np

from .closedloop import SETTINGS, episode, small
from .common import WORK, protocol, work_through, write_json, write_npz
from .models import load, observation
from .scenes import tasks_of
from .sim import Scene
from .success import open_episode, variants

NORMAL = {"normal": True}
SIDES = {  # condition: (what the imagination sees, what the action side sees)
    "both_shifted": ({}, {}), "imagination_normal": (NORMAL, {}), "action_normal": ({}, NORMAL),
    "both_normal": (NORMAL, NORMAL)}
REPAIRS = ("decoded", "matched")
FRAME = 224  # Fast-WAM's clip: the front camera on the left half, the wrist camera on the right half


# --- the same moment in the scene's normal look ------------------------------------------------------------------------
class Twin:
    """The original scene of a LIBERO-Plus variant. It only draws: before every picture it takes over where the robot and
    the objects are in the changed scene, at that very instant. Table, walls, lights, cameras and noise are its own."""

    PARTS = {"body": ("xpos", "xquat", "xmat", "xipos", "ximat"), "geom": ("geom_xpos", "geom_xmat"),
             "site": ("site_xpos", "site_xmat")}

    def __init__(self, live, task, state, **options):
        self.scene = Scene(task, state, **options)
        try:
            self.pairs = self.match(live)
            if self.scene.env.noise:
                raise RuntimeError("The normal scene has sensor noise")
            self.apart = self.compare(live)
        except Exception:
            self.scene.close()
            raise

    def close(self):
        self.scene.close()

    def moving(self, scene):
        """{name: id} of every body of the robot, the objects and the fixtures."""
        import mujoco

        model, objects = scene.model._model, set(scene.bodies)
        name = lambda i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(i)) or f"body {i}"
        out = {}
        for body in range(1, model.nbody):
            up = body
            while up > 0 and up not in objects and not name(up).startswith(("robot0", "gripper0", "mount0")):
                up = int(model.body_parentid[up])
            if up > 0:
                out[name(body)] = body
        return out

    def match(self, live):
        """[(kind, ids here, ids in the changed scene)] of everything that moves."""
        here, there = self.moving(self.scene), self.moving(live)
        if set(here) != set(there):
            raise RuntimeError(f"The normal scene has other things in it: {sorted(set(here) ^ set(there))[:5]}")
        names = sorted(here)
        out = [("body", np.array([here[n] for n in names]), np.array([there[n] for n in names]))]
        mine, other = self.scene.model._model, live.model._model
        for kind, sizes in (("geom", "geom_size"), ("site", "site_size")):
            of = lambda model, body: np.flatnonzero(getattr(model, f"{kind}_bodyid") == body)
            ids = [(of(mine, here[n]), of(other, there[n])) for n in names]
            if any(len(a) != len(b) or not np.array_equal(getattr(mine, sizes)[a], getattr(other, sizes)[b]) for a, b in ids):
                raise RuntimeError(f"The normal scene's things are built differently ({kind})")
            out.append((kind, np.concatenate([a for a, _ in ids]), np.concatenate([b for _, b in ids])))
        return out

    def follow(self, live):
        """Put everything where it is in the changed scene now, and the cameras and lights with it."""
        import mujoco

        mine, other = self.scene.sim.data._data, live.sim.data._data
        for kind, here, there in self.pairs:
            for part in self.PARTS[kind]:
                getattr(mine, part)[here] = getattr(other, part)[there]
        mujoco.mj_camlight(self.scene.model._model, mine)

    def images(self, live, resolution):
        """Both cameras of the normal scene, at this moment of the changed one."""
        self.follow(live)
        try:
            return self.scene.images(resolution)
        finally:
            live.draw_here()

    def compare(self, live):
        """How well the two scenes go together: the largest distance between anything that moves in the two after each one's
        own warm-up (metres), the share of pixels that taking over the positions changes, and the largest difference in place
        or size of the parts that stand still, such as the table (None: they are not built from the same number of parts)."""
        mine, other = self.scene.sim.data._data, live.sim.data._data
        far = max(float(np.abs(getattr(mine, part)[here] - getattr(other, part)[there]).max())
                  for kind, here, there in self.pairs for part in self.PARTS[kind][:1])
        _, here, there = next(pair for pair in self.pairs if pair[0] == "geom")
        still = [np.concatenate([np.delete(np.array(data.geom_xpos), used, 0), np.delete(np.array(model.geom_size), used, 0)], 1)
                 for data, model, used in ((mine, self.scene.model, here), (other, live.model, there))]
        rest = float(np.abs(still[0] - still[1]).max()) if still[0].shape == still[1].shape else None
        before, after = self.scene.images(256), self.images(live, 256)
        return {"metres": far, "pixels": float(np.mean([(before[c] != after[c]).any(-1).mean() for c in before])), "still": rest}


def open_pair(proto, tasks, plus, row, model, twin=True):
    """The changed scene of an episode with its normal twin, and the episode's seed."""
    scene, seed = open_episode(proto, tasks, plus, row, model)
    if not twin:
        return scene, seed
    try:
        state = plus[str(row["variant"])][1]()[0]
        scene.twin = Twin(scene, tasks[row["task"]][0], state, warmup=SETTINGS[model]["wait"], seed=scene.seeds[0],
                          episode_seed=scene.seeds[1])
        scene.draw_here()
        return scene, seed
    except Exception:
        scene.close()
        raise


# --- what the policy acts on ----------------------------------------------------------------------------------------------
class TwoViews:
    """The video is imagined from ``look``, the actions are made from what the episode shows the policy. LingBot-VA
    remembers its episode, so it has one memory per view; both are told what was really done."""

    def __init__(self, look):
        self.look, self.calls, self.dreaming, self.policy = look, 0, None, None
        self.gaps = []

    def decide(self, policy, scene, seen, other, seed, call):
        self.policy, self.calls = policy, self.calls + 1
        other = observation(other, seen.state, seen.instruction)
        if policy.name == "lingbot_va":
            return self.side_by_side(policy, seen, other, seed, call)
        mine, its = (policy.observe(x.cameras, x.state, x.instruction) for x in (seen, other))
        dream = policy.run(its, seed)
        shown = policy.run(mine, seed, **{"imagined" if policy.name == "openwam" else "future": dream.used})
        self.gaps.append(float(np.abs(shown.commands - dream.commands)[:, :6].mean()))
        return shown.commands

    def side_by_side(self, policy, seen, other, seed, call):
        acting = policy.memory()
        if call == 0:
            policy.begin(other)
        else:
            policy.recall(self.dreaming)
        dream = policy.run(other, seed, chunk=call, video_seed=seed, act=False)
        self.dreaming = policy.memory()
        policy.recall(acting)
        shown = policy.run(seen, seed, future=dream.own, chunk=call, video_seed=seed)
        self.dreaming["adapter"]["_last_chunk"] = policy.adapter._last_chunk  # what is really done now
        return shown.commands

    def saw(self, images):
        if self.dreaming is not None:
            frame = self.policy.adapter.prepare_observation(observation(images, {}, "")).image
            self.dreaming["adapter"]["_frames"].append(frame)

    def kept(self):
        return {}

    def report(self):
        return {"calls": self.calls, "action_change": self.gaps}


class Repaired:
    """Fast-WAM acts on its own video after it was decoded and encoded again, with its colours matched or as they are."""
    look = {}

    def __init__(self, matched):
        self.matched, self.colours, self.factors = matched, [], []

    def decide(self, policy, scene, seen, other, seed, call):
        prepared = policy.observe(seen.cameras, seen.state, seen.instruction)
        own = policy.run(prepared, seed)
        clip = policy.own_frames(own)
        clip[0] = policy.frames({key: np.repeat(value[None], 9, axis=0) for key, value in seen.cameras.items()})[0]
        halves = clip.reshape(9, FRAME, 2, FRAME, 3)
        self.colours.append(halves.mean((1, 3), dtype=np.float64).astype(np.float32))  # [frame, camera, colour]
        if self.matched:
            clip, factors = matched(clip)
            self.factors.append(factors)
        return policy.run(prepared, seed, future=policy.encode_rgb(clip)).commands

    def saw(self, images):
        pass

    def kept(self):
        out = {"colours": np.stack(self.colours)} if self.colours else {}
        return {**out, **({"factors": np.stack(self.factors)} if self.factors else {})}

    def report(self):
        if not self.colours:
            return {}
        x = np.stack(self.colours)  # [call, frame, camera, colour]
        return {"calls": len(x), "brighter_by": float((x[:, 1:, 0].mean((1, 2)) / x[:, 0, 0].mean(1) - 1).mean())}


def matched(clip, rounds=6, keep=0.5):
    """The clip with the colours of every imagined frame brought back to the first, real one: one factor per colour and
    camera, fitted on the half of the camera's pixels that fit best, so that the arm and what moves drop out.
    -> (clip, factors [8 frames, 2 cameras, 3 colours])."""
    clip, factors = np.array(clip), np.ones((len(clip) - 1, 2, 3))
    for camera in (0, 1):
        half = slice(camera * FRAME, (camera + 1) * FRAME)
        real = clip[0, :, half].reshape(-1, 3).astype(np.float64)
        for i in range(1, len(clip)):
            dream, use = clip[i, :, half].reshape(-1, 3).astype(np.float64), np.ones(len(real), bool)
            for _ in range(rounds):
                factor = np.clip(real[use].mean(0) / np.maximum(dream[use].mean(0), 1.0), 0.2, 5.0)
                miss = np.abs(dream * factor - real).sum(1)
                use = miss <= np.quantile(miss, keep)
            factors[i - 1, camera] = factor
            clip[i, :, half] = np.clip(np.rint(clip[i, :, half] * factor), 0, 255).astype(np.uint8)
    return clip, factors.astype(np.float32)


# --- the episodes ---------------------------------------------------------------------------------------------------------
def note_path(variant):
    """What the look over all scenes wrote down about this one (e1e3.more scenes)."""
    return WORK / "scenes" / "views" / f"v{variant}.json"


def rows_of(proto, model):
    """The episodes of a model: every variant once per seed, seed by seed, with the four kinds of change taking turns."""
    plan, rows = proto["more"]["views"], []
    kinds = {}
    for key, row in proto["full"]["variants"].items():
        if row["category"] in plan["categories"] and int(key) in plan.get("only", (int(key),)):
            kinds.setdefault(row["category"], []).append((int(key), row))
    for seed in plan["seeds"][model]:
        for i in range(max(map(len, kinds.values()))):
            for kind in plan["categories"]:
                if i < len(kinds[kind]):
                    key, row = kinds[kind][i]
                    rows.append({"name": f"v{key}_{seed}", "variant": key, "index": key, "trial": 0, "seed": seed,
                                 "task": row["task"], "category": kind})
    return rows


def episodes_of(proto, model):
    """[(name, condition, episode)]: all conditions of an episode close together, so that an early stop still leaves
    complete comparisons."""
    out = []
    for row in rows_of(proto, model):
        extra = REPAIRS if model == "fastwam" and row["category"] == "Light Conditions" else ()
        out += [(f"{condition}/{row['name']}", condition, row) for condition in (*SIDES, *extra)]
    return out


def looks_of(condition):
    """(how the action side sees the scene, what replaces the policy's own call or None)."""
    if condition in REPAIRS:
        return {}, Repaired(condition == "matched")
    dreams, acts = SIDES[condition]
    return acts, None if dreams == acts else TwoViews(dreams)


def run_episode(policy, proto, tasks, plus, name, condition, row, folder, limit=None):
    began, note = time.perf_counter(), json.loads(note_path(row["variant"]).read_text())
    if "error" in note:
        write_json(folder / f"{name}.json", {"model": policy.name, "condition": condition, "episode": row,
                                             "skipped": f"the scene cannot be used: {note['error']}"})
        return
    acts, future = looks_of(condition)
    twin = NORMAL in (acts, getattr(future, "look", None))
    scene, seed = open_pair(proto, tasks, plus, row, policy.name, twin)
    try:
        summary, arrays = episode(policy, scene, scene.warm, seed, look=acts, future=future, limit=limit)
        summary.update({"model": policy.name, "condition": condition, "episode": row,
                        "twin": scene.twin.apart if twin else None, "instruction": scene.instruction, "total_seconds": time.perf_counter() - began})
        write_npz(folder / f"{name}.npz", small(arrays))
        write_json(folder / f"{name}.json", summary)
        print(f"{policy.name} {name}: {'solved' if summary['success'] else 'not solved'} in {summary['steps']} steps, "
              f"{summary['total_seconds']:.0f} s", flush=True)
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-steps", type=int, default=40 if os.environ.get("E1E3_TINY") else None)
    args = parser.parse_args()
    proto, folder = protocol(), WORK / "results" / "views" / args.model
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
