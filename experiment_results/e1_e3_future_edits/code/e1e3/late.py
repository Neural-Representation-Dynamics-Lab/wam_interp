"""The target position test again, closer to the grasp.

The one-chunk tests start where an episode starts. There LingBot-VA's hand is still far from the target after its two
chunks, and it does not follow a really moved target either, so the test could not say anything. Here every start is taken
from the policy's own normal episode (stage "competence", condition plain): its commands are repeated exactly up to a point
shortly before the hand first touches the target, and the same eight cells start from there.

  live view   the target where it is, or really moved 3 cm since the start of the episode (the arm did the same in both)
  arm shown   what the policy really did next in that episode (A0), or the same path moved 3 cm sideways (A1)
  target shown  in place (T0) or moved 3 cm (T1)

Two runs give the four clips: A0 with the target in place, A1 with the target really moved. In each, the target is also
drawn at its other place without being moved, so the arm's motion is the same to the last pixel in both clips of a pair.
The end of the arm's path is read off one step before the hand first touches the target.

    python -m e1e3.late --model fastwam
"""
import argparse
import json
import time

import numpy as np

from .clips import open_scene
from .common import WORK, protocol, work_through, write_json, write_npz
from .gate import largest, putback
from .models import LingBotStream, load, observation, rms
from .onechunk import EXACT, by_frame, gap, keep
from .pick_place import POSITION_SCALE
from .results import target_effects
from .scenes import FORMATS, Edits, parse, tasks_of
from .sim import CAMERAS

CELLS = {f"L{l}T{t}A{a}": (("plain", "target")[l], f"T{t}A{a}") for l in (0, 1) for t in (0, 1) for a in (0, 1)}
LIVES = ("plain", "target")
SMOOTH = 16  # steps over which the arm's shift grows, as in the drift of the success stage


# --- where to start ---------------------------------------------------------------------------------------------------
def recorded(model, name):
    """Commands and path of the policy's normal episode from this start, or None."""
    path = WORK / "results" / "competence" / model / "plain" / f"{name}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return {key: np.asarray(data[key], np.float64) for key in ("commands", "eef", "objects")}


def first_touch(scene, base, commands, name):
    """The first step in which the robot touches this object (None: it never does)."""
    from wam_interp.experiments.simulator_libero import RobotContactCapture

    geoms = set(scene.object_geoms(name).tolist())
    scene.load(base.after)
    with RobotContactCapture(scene.env) as contacts:
        contacts.enabled = True
        for step, command in enumerate(commands, 1):
            scene.step(command)
            if any(a in geoms or b in geoms for event in contacts.events for a, b, _ in event["pairs"]):
                return step
            contacts.events.clear()
    return None


def window(model, touch, rules):
    """(first step, number of the chunk that starts there, steps until the arm's path is read off)."""
    end = touch - 1
    if model != "lingbot_va":
        start = max(0, end - 32)
        return start, 0, end - start
    chunk = 0  # its chunks start at 0, 12, 28, 44 and so on
    while chunk_start(chunk + 1) <= end - rules["lingbot_lead_steps"]:
        chunk += 1
    start = chunk_start(chunk)
    return start, chunk, min(end - start, chunk_start(chunk + 2) - start)


def chunk_start(chunk):
    return 0 if chunk == 0 else 12 + 16 * (chunk - 1)


# --- pictures and paths -------------------------------------------------------------------------------------------------
def repeat(scene, base, commands, looks, size, every):
    """Do the first commands of an episode again from its start -> what is where, and what is seen: at every step if
    ``every``, otherwise only at the end. {"shots": [{look: images}], "states", "eef", "objects", "after"}."""
    wanted = {key: (look, size) for key, look in looks.items()}
    first, proprio = scene.observe(base, wanted)
    scene.load(base.after)
    shots, states, eef, objects = [first], [proprio], [scene.eef()], [scene.object_positions()]
    for i, command in enumerate(commands, 1):
        shot, see = {}, every or i == len(commands)
        scene.step(command, (lambda: shot.update(scene.shots(wanted))) if see else None)
        if see:
            shots.append(shot)
            states.append(scene.robot_state())
        eef.append(scene.eef())
        objects.append(scene.object_positions())
    return {"shots": shots, "states": states, "eef": np.stack(eef), "objects": np.stack(objects), "after": scene.save()}


def alongside(scene, plain, moved, commands, offset, smooth=SMOOTH):
    """The commands that take the arm from the state ``moved`` along the path that ``commands`` take from the state
    ``plain``, moved sideways: the shift grows over the first steps. Each command is aimed again from where the arm is."""
    site = scene.inner.robots[0].eef_site_id
    here = lambda: scene.sim.data.site_xpos[site].copy()
    scene.load(plain)
    path, out = [], []
    for command in commands:
        path.append(here())
        scene.step(command)
    scene.load(moved)
    for i, command in enumerate(commands):
        part = min((i + 1) / smooth, 1.0)
        part = part * part * (3 - 2 * part)
        new = np.array(command, np.float64)
        new[:3] += (path[i] + part * np.r_[offset, 0.0] - here()) / POSITION_SCALE
        out.append(new)
        scene.step(new)
    return np.stack(out)


def film(scene, start, commands, looks, size, steps):
    """Run commands from a state -> ({look: [images at the steps]}, path of the hand)."""
    wanted, frames, eef = {key: (look, size) for key, look in looks.items()}, {key: [] for key in looks}, []
    scene.load(start)
    eef.append(scene.eef())
    for i, command in enumerate(commands, 1):
        shot = {}
        scene.step(command, (lambda: shot.update(scene.shots(wanted))) if i in steps else None)
        for key, images in shot.items():
            frames[key].append(images)
        eef.append(scene.eef())
    return frames, np.stack(eef)


def stacked(frames):
    return {camera: np.stack([f[camera] for f in frames]) for camera in CAMERAS}


class LateStart:
    """Everything about one start that needs no model: the window, the two live views and the four clips."""

    def __init__(self, proto, tasks, name, model):
        self.proto, self.name, self.model, self.rules = proto, name, model, proto["more"]["late"]
        self.task, self.state = parse(name)
        self.scene = open_scene(proto, tasks, self.task, self.state)
        self.meta = {"unit": name, "model": model, "task": self.task, "state": self.state}
        try:
            self.skipped = self.build(tasks)
        except Exception:
            self.scene.close()
            raise

    def build(self, tasks):
        """-> why this start is left out, or None."""
        scene, rules, limits = self.scene, self.rules, self.proto["limits"]
        old = recorded(self.model, self.name)
        edits = Edits(self.proto, scene, self.task, self.state)
        edits.again({k: v for k, v in self.proto["full"]["starts"][self.name].items() if k == "sign"})
        self.bases, target = {key: edits.bases[key] for key in LIVES}, edits.target
        touch = first_touch(scene, self.bases["plain"], old["commands"], target)
        if touch is None:
            return "the policy never touches the target in its normal episode"
        start, self.chunk, self.steps = window(self.model, touch, rules)
        self.start, length = start, 28 if self.model == "lingbot_va" and self.chunk == 0 else 32
        self.meta.update(touch=touch, start=start, chunk=self.chunk, steps=self.steps, target=target,
                         side=(edits.side * edits.sign).tolist())
        if self.steps < rules["least_steps"]:
            return f"the hand touches the target already in step {touch}"
        size, every = FORMATS[self.proto["full"]["forms"][self.model]][0], self.model == "lingbot_va"
        done = self.done = old["commands"][:start]
        a0 = old["commands"][start:start + length]
        if len(a0) < length:  # the episode ended: stay where it ended
            a0 = np.concatenate([a0, np.tile(np.r_[np.zeros(6), a0[-1, 6]], (length - len(a0), 1))])

        # the two live views at the start, and what was seen until then
        self.lives = {key: repeat(scene, self.bases[key], done, {"live": {}}, size, every) for key in LIVES}
        plain, moved = self.lives["plain"], self.lives["target"]
        off = float(np.abs(plain["eef"] - old["eef"][:start + 1]).max())
        if off > 1e-4:
            raise RuntimeError(f"Repeating the recorded commands leads elsewhere ({1000 * off:.2f} mm)")
        index = scene.objects.index(target)
        offset = moved["objects"][-1][index] - plain["objects"][-1][index]
        others = np.delete(moved["objects"][-1] - plain["objects"][-1], index, 0)
        self.meta.update(offset_m=offset.tolist(), arm_apart_m=float(np.abs(moved["eef"][-1] - plain["eef"][-1]).max()),
                         others_apart_m=float(np.abs(others).max()))
        if (abs(np.linalg.norm(offset[:2]) - np.linalg.norm(edits.offset)) > limits["drift_m"]
                or self.meta["arm_apart_m"] > limits["others_moved_m"]
                or self.meta["others_apart_m"] > limits["others_moved_m"]):
            return "the moved target is touched before the test starts"

        # the clips: two runs, each with the target drawn at both places
        a1 = alongside(scene, plain["after"], moved["after"], a0, offset[:2])
        steps = range(1, length + 1) if every else [s for s in FORMATS["256"][1] if s]
        self.clips, self.scripts, zero = {}, {}, {}
        for arm, live, commands, looks in (
                ("A0", "plain", a0, {"T0": {}, "T1": {"shift": (target, tuple(offset[:2]))}}),
                ("A1", "target", a1, {"T1": {}, "T0": {"shift": (target, tuple(-offset[:2]))}})):
            zero = self.first_frames(live, looks, size)
            frames, eef = film(scene, self.lives[live]["after"], commands, looks, size, steps)
            for shown in looks:
                self.clips[f"{shown}{arm}"] = stacked([zero[shown], *frames[shown]])
                self.scripts[f"{shown}{arm}"] = eef
        ends = {arm: self.scripts[f"T0{arm}"][self.steps] for arm in ("A0", "A1")}
        shift = float((ends["A1"] - ends["A0"])[:2] @ np.array(self.meta["side"]))
        change = {c: float((self.clips["T0A0"][c][0] != self.clips["T1A0"][c][0]).any(-1).mean()) for c in CAMERAS}
        self.meta.update(arm_shift_m=shift, changed_pixels=change)
        low, high = limits["moved_target_m"]
        if not low <= shift <= high:
            return f"the arm shown ends {100 * shift:.1f} cm further instead of 3 cm"
        if max(change.values()) < self.proto["visibility"]["changed_pixels"]:
            return "the moved target can hardly be seen"
        return None

    reference = "T0A0"

    def past(self, clip):
        """What was seen up to the start in the scene that a clip shows, step by step (LingBot-VA)."""
        return [shot["live"] for shot in self.lives[{"T0": "plain", "T1": "target"}[clip[:2]]]["shots"]]

    def first_frames(self, live, looks, size):
        """The picture at the start under each look."""
        base = self.bases[live]
        if self.start == 0:
            return self.scene.observe(base, {key: (look, size) for key, look in looks.items()})[0]
        return repeat(self.scene, base, self.done, looks, size, False)["shots"][-1]

    def close(self):
        self.scene.close()


# --- the policy at this start -------------------------------------------------------------------------------------------
def relive(policy, seen, commands, chunks):
    """LingBot-VA's memory after the first chunks of a recorded episode. seen: what was observed at every step."""
    policy.begin(seen[0])
    for chunk in range(chunks):
        first, last = chunk_start(chunk), chunk_start(chunk + 1)
        policy.lived_through(seen[first], chunk, commands[first:last])
        for step in range(first, last):
            policy.saw(seen[step + 1], commands[step])
    policy.write_down()
    return policy.memory(copy=True)


class OneCall:
    """Fast-WAM and OpenWAM remember nothing: one call from the start state."""

    def __init__(self, policy, start):
        self.policy, self.start = policy, start
        self.seen = {key: policy.observe(live["shots"][-1]["live"], live["states"][-1], start.scene.instruction)
                     for key, live in start.lives.items()}
        self.videos = {key: policy.encode(clip) for key, clip in start.clips.items()}
        base = self.videos[start.reference]
        self.sizes = {key: {"all": rms(v, base), "frames": by_frame(v, base)} for key, v in self.videos.items()
                      if key != start.reference}

    def play(self, live, future, seed):
        """-> (path of the hand, commands, the runs). future: a clip's name, or None for the model's own video."""
        run = self.policy.run(self.seen[live], seed, future=None if future is None else self.videos[future])
        scene, eef = self.start.scene, []
        scene.load(self.start.lives[live]["after"])
        eef.append(scene.eef())
        for command in run.commands:
            scene.step(command)
            eef.append(scene.eef())
        return np.stack(eef), run.commands, [run]

    def put_back(self, seed):
        own = self.policy.run(self.seen["plain"], seed)
        return gap(self.policy.run(self.seen["plain"], seed, **putback(self.policy, own)), own)

    def clip_start(self, live, future, runs):
        return largest(self.videos[future][:, :, :1], self.policy.anchor(runs[0]))


class TwoChunks:
    """LingBot-VA remembers the episode: it first lives through what was recorded, then runs two chunks."""

    def __init__(self, policy, start):
        self.policy, self.start, self.chunk = policy, start, start.chunk
        self.size = FORMATS[policy.form][0]
        self.seen = {key: [observation(shot["live"], state, start.scene.instruction)
                           for shot, state in zip(live["shots"], live["states"])] for key, live in start.lives.items()}
        self.memories = {key: relive(policy, seen, start.done, start.chunk) for key, seen in self.seen.items()}
        self.videos = {key: self.encode(start.past(key), clip) for key, clip in start.clips.items()}
        skip = int(self.chunk == 0)  # an episode's first latent is the frame it really starts from
        size = lambda a, b: float((a[:, :, skip:].float() - b[:, :, skip:].float()).pow(2).mean().sqrt())
        self.sizes = {key: {"all": size(v, self.videos[start.reference])} for key, v in self.videos.items()
                      if key != start.reference}

    def encode(self, past, clip):
        """A clip as what follows the pictures seen so far."""
        import torch

        stream, frames = LingBotStream(self.policy), self.policy.tensors(clip)
        if self.chunk == 0:
            return torch.cat([stream.follow(frames[:1]), stream.ahead(frames[1:])], 2)
        past = self.policy.tensors(stacked(past))
        stream.follow(past[:1])
        for chunk in range(self.chunk):
            stream.follow(past[chunk_start(chunk) + 1:chunk_start(chunk + 1) + 1])
        return stream.ahead(frames[1:])

    def begin(self, live):
        self.policy.recall(self.memories[live], copy=True)
        self.start.scene.load(self.start.lives[live]["after"])
        return self.seen[live][-1]

    def play(self, live, future, seed):
        policy, scene, seen = self.policy, self.start.scene, self.begin(live)
        eef, commands, runs = [scene.eef()], [], []
        for i in (0, 1):
            video = None if future is None else policy.chunk_of(self.videos[future], i)
            runs.append(policy.run(seen, seed, future=video, chunk=self.chunk + i))
            for command in runs[-1].commands:
                shot = {}
                scene.step(command, lambda: shot.update(scene.shots({"live": ({}, self.size)})) if i == 0 else None)
                eef.append(scene.eef())
                commands.append(command)
                if i == 0:
                    seen = observation(shot["live"], scene.robot_state(), scene.instruction)
                    policy.saw(seen, command)
        return np.stack(eef), np.stack(commands), runs

    def put_back(self, seed):
        seen = self.begin("plain")
        own = self.policy.run(seen, seed, chunk=self.chunk)
        return gap(self.policy.run(seen, seed, future=own.used, chunk=self.chunk), own)

    def clip_start(self, live, future, runs):
        return None if self.chunk else largest(self.videos[future][:, :, :1], self.policy.anchor(runs[0]))


def run_start(policy, tasks, proto, name, out):
    began = time.time()
    start = LateStart(proto, tasks, name, policy.name)
    try:
        if start.skipped:
            write_json(out, {**start.meta, "skipped": start.skipped})
            return
        test = (TwoChunks if policy.name == "lingbot_va" else OneCall)(policy, start)
        arrays, clip_start = {}, {}
        for seed in proto["seeds"]:
            for cell, (live, future) in {**CELLS, "own": ("plain", None), "own:target": ("target", None)}.items():
                eef, commands, runs = test.play(live, future, seed)
                keep(arrays, seed, cell, eef, commands)
                if future is not None:
                    clip_start[cell] = test.clip_start(live, future, runs)
        back = test.put_back(proto["seeds"][0])
        if back > EXACT:
            raise RuntimeError(f"Putting the model's own future back changed its actions by {back:.3g}")
        for key, eef in start.scripts.items():
            arrays[f"script/{key}/eef"] = eef.astype(np.float32)
        arrays["side"] = np.array(start.meta["side"])
        meta = {**start.meta, "cells": list(CELLS), "seeds": proto["seeds"], "latent_change": test.sizes,
                "clip_start": clip_start, "checks": {"putback": back}, "seconds": time.time() - began}
        more = {key: arrays.pop(key) for key in list(arrays) if key.endswith("/commands")}
        write_npz(WORK / "results" / "late_more" / policy.name / f"{name}.npz", more)
        write_npz(out.with_suffix(".npz"), arrays)
        write_json(out, {**meta, "response": first_look(arrays, meta)})
        print(f"{policy.name} {name}: from step {start.start}, read off after {start.steps} more, "
              f"{meta['seconds']:.0f} s", flush=True)
    finally:
        start.close()


def first_look(arrays, meta):
    """The effects of this start, as a share of the shift that is shown."""
    from .results import Start

    start = Start.__new__(Start)
    start.fill(meta, arrays)
    return target_effects(start)


def names_of(proto, model):
    """The starts whose normal episode there is."""
    return [n for n in proto["more"]["late"]["starts"][model]
            if (WORK / "results" / "competence" / model / "plain" / f"{n}.npz").exists()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--only", nargs="+", help="only these starts")
    parser.add_argument("--no-model", action="store_true", help="only look at the starts, on the CPU")
    args = parser.parse_args()
    proto, folder = protocol(), WORK / "results" / "late" / args.model
    names = args.only or names_of(proto, args.model)
    if args.no_model:
        tasks = tasks_of(proto)
        for name in names:
            start = LateStart(proto, tasks, name, args.model)
            print(json.dumps({**start.meta, "skipped": start.skipped}), flush=True)
            start.close()
        return
    if all((folder / f"{n}.json").exists() for n in names):
        print("nothing left to do")
        return
    tasks = tasks_of(proto)
    policy = load(args.model, WORK / "weights")
    failed = work_through([(n, n) for n in names], lambda n: folder / f"{n}.json",
                          lambda n, _: run_start(policy, tasks, proto, n, folder / f"{n}.json"))
    if failed:
        raise SystemExit(f"{len(failed)} starts failed: {failed}")


if __name__ == "__main__":
    main()
