"""The arm or the objects, one chunk at a time, from two points of the policy's own normal episodes:

  reach   on the way to the target: shortly before the hand first touches it (the start of e1e3.late)
  carry   while the first object it takes is on its way

The future is what the policy really did next, as a clip: as it was (plain), or with the arm or the objects left out or
standing still (see e1e3.parts). Before the first touch the objects do not move anyway, so there arm_frozen and all_frozen are
the same picture (LingBot-VA's clip can end a few steps after it). While something is carried they are not.

    python -m e1e3.partchunk --model fastwam
"""
import argparse
import json
import time

import numpy as np

from .clips import open_scene
from .common import WORK, protocol, work_through, write_json, write_npz
from .late import OneCall, TwoChunks, chunk_start, film, first_touch, recorded, repeat, stacked, window
from .models import load
from .onechunk import EXACT, keep
from .parts import EDITS
from .scenes import FORMATS, Edits, parse, tasks_of
from .sim import CAMERAS

POINTS = ("reach", "carry")
CLIPS = ("plain", *EDITS)


def carried(old, objects, lift):
    """(name, first step at which it is lifted, step at which it is let go) of the first object that the policy lifts."""
    height = old["objects"][:, :, 2] - old["objects"][0, :, 2]
    closed = np.r_[old["commands"][:, 6] > 0, False]
    for step in range(1, len(height)):
        up = np.flatnonzero(height[step] >= lift)
        if len(up) and closed[step - 1]:
            end = step
            while end < len(closed) and closed[end]:
                end += 1
            return objects[int(up[np.argmax(height[step][up])])], step, end
    return None


def carry_window(model, lifted, let_go, rules):
    """(first step, chunk, steps until the path is read off): the middle of the way, for LingBot-VA at the start of a chunk."""
    if model != "lingbot_va":
        start = max(lifted, min((lifted + let_go) // 2 - 16, let_go - 32))
        return start, 0, min(32, let_go - start)
    chunk = 1
    while chunk_start(chunk) < lifted:
        chunk += 1
    while chunk_start(chunk + 1) + 32 <= let_go and chunk_start(chunk + 1) + 16 <= (lifted + let_go) // 2:
        chunk += 1
    return chunk_start(chunk), chunk, min(32, let_go - chunk_start(chunk))


class PartStart:
    """Everything about one start that needs no model: the point in the episode, what is seen there and the six clips."""
    reference = "plain"

    def __init__(self, proto, tasks, name, model, point):
        self.proto, self.name, self.model, self.point = proto, name, model, point
        self.task, self.state = parse(name)
        self.scene = open_scene(proto, tasks, self.task, self.state)
        self.meta = {"unit": name, "model": model, "point": point, "task": self.task, "state": self.state}
        try:
            self.skipped = self.build()
        except Exception:
            self.scene.close()
            raise

    def build(self):
        """-> why this start is left out, or None."""
        scene, rules, more = self.scene, self.proto["more"]["partchunk"], self.proto["more"]
        old, edits = recorded(self.model, self.name), Edits(self.proto, scene, self.task, self.state)
        base = edits.bases["plain"]
        if self.point == "reach":
            touch = first_touch(scene, base, old["commands"], edits.target)
            if touch is None:
                return "the policy never touches the target in its normal episode"
            start, self.chunk, self.steps = window(self.model, touch, more["late"])
            self.meta.update(object=edits.target, touch=touch)
        else:
            found = carried(old, scene.objects, rules["lift_m"])
            if found is None:
                return "the policy lifts nothing in its normal episode"
            start, self.chunk, self.steps = carry_window(self.model, *found[1:], rules)
            self.meta.update(object=found[0], lifted=found[1], let_go=found[2])
        self.start, length = start, 28 if self.model == "lingbot_va" and self.chunk == 0 else 32
        self.meta.update(start=start, chunk=self.chunk, steps=self.steps)
        if self.steps < rules["least_steps"]:
            return f"only {self.steps} steps are left at this point"
        size, every = FORMATS[self.proto["full"]["forms"][self.model]][0], self.model == "lingbot_va"
        self.done = old["commands"][:start]
        script = old["commands"][start:start + length]
        if len(script) < length:  # the episode ended: stay where it ended
            script = np.concatenate([script, np.tile(np.r_[np.zeros(6), script[-1, 6]], (length - len(script), 1))])

        # what was seen until then, also with the arm or the objects left out, and where everything was drawn last
        hidden = {key: look for key, look in EDITS.items() if "hide" in look}
        scene.remember = True
        self.lives = {"plain": repeat(scene, base, self.done, {"live": {}, **hidden}, size, every)}
        places, scene.remember = scene.drawn, False
        plain = self.lives["plain"]
        off = float(np.abs(plain["eef"] - old["eef"][:start + 1]).max())
        if off > 1e-4:
            raise RuntimeError(f"Repeating the recorded commands leads elsewhere ({1000 * off:.2f} mm)")
        looks = {"plain": {}, **{key: look if "hide" in look else {"freeze": (look["freeze"], places)}
                                 for key, look in EDITS.items()}}
        steps = range(1, length + 1) if every else [s for s in FORMATS["256"][1] if s]
        frames, eef = film(scene, plain["after"], script, looks, size, steps)
        zero = plain["shots"][-1]
        self.clips = {key: stacked([zero.get(key, zero["live"]), *frames[key]]) for key in looks}
        self.scripts = {"plain": eef}
        way = np.linalg.norm(eef[self.steps] - eef[0])
        self.meta.update(way_m=float(way), changed_pixels={key: {c: float(
            (self.clips[key][c] != self.clips["plain"][c]).any(-1).mean()) for c in CAMERAS} for key in EDITS})
        return None if way > 0.03 else f"the hand moves only {100 * way:.1f} cm at this point"

    def past(self, clip):
        return [shot.get(clip, shot["live"]) for shot in self.lives["plain"]["shots"]]

    def close(self):
        self.scene.close()


def run_start(policy, tasks, proto, point, name, out):
    began = time.time()
    start = PartStart(proto, tasks, name, policy.name, point)
    try:
        if start.skipped:
            write_json(out, {**start.meta, "skipped": start.skipped})
            return
        test = (TwoChunks if policy.name == "lingbot_va" else OneCall)(policy, start)
        arrays = {"script/plain/eef": start.scripts["plain"].astype(np.float32)}
        for seed in proto["seeds"]:
            for cell in (*CLIPS, "own"):
                eef, commands, _ = test.play("plain", None if cell == "own" else cell, seed)
                keep(arrays, seed, cell, eef, commands)
        back = test.put_back(proto["seeds"][0])
        if back > EXACT:
            raise RuntimeError(f"Putting the model's own future back changed its actions by {back:.3g}")
        meta = {**start.meta, "cells": [*CLIPS, "own"], "seeds": proto["seeds"], "latent_change": test.sizes,
                "checks": {"putback": back}, "seconds": time.time() - began}
        write_npz(out.with_suffix(".npz"), arrays)
        write_json(out, {**meta, "way": ways(meta, arrays)})
        print(f"{policy.name} {point} {name}: from step {start.start}, {meta['seconds']:.0f} s", flush=True)
    finally:
        start.close()


def ways(meta, arrays):
    """{cell: how far the hand goes along the way that the plain clip shows, as a share of it}, mean over the seeds."""
    steps, script = meta["steps"], np.asarray(arrays["script/plain/eef"], float)
    way = script[steps] - script[0]
    return {cell: float(np.mean([(np.asarray(arrays[f"{seed}/{cell}/eef"], float)[steps] - script[0]) @ way / (way @ way)
                                 for seed in meta["seeds"]])) for cell in meta["cells"]}


def names_of(proto, model):
    """[point/start], both points of a start one after the other, for starts whose normal episode there is."""
    return [f"{point}/{n}" for n in proto["more"]["partchunk"]["starts"][model] for point in POINTS
            if (WORK / "results" / "competence" / model / "plain" / f"{n}.npz").exists()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--only", nargs="+", help="only these, for example carry/t4_s5")
    parser.add_argument("--no-model", action="store_true", help="only look at the starts, on the CPU")
    args = parser.parse_args()
    proto, folder = protocol(), WORK / "results" / "partchunk" / args.model
    names = args.only or names_of(proto, args.model)
    if args.no_model:
        tasks = tasks_of(proto)
        for unit in names:
            start = PartStart(proto, tasks, unit.split("/")[1], args.model, unit.split("/")[0])
            print(json.dumps({**start.meta, "skipped": start.skipped}), flush=True)
            start.close()
        return
    if all((folder / f"{n}.json").exists() for n in names):
        print("nothing left to do")
        return
    tasks = tasks_of(proto)
    policy = load(args.model, WORK / "weights")
    failed = work_through([(n, n) for n in names], lambda n: folder / f"{n}.json", lambda n, _: run_start(
        policy, tasks, proto, *n.split("/"), folder / f"{n}.json"))
    if failed:
        raise SystemExit(f"{len(failed)} starts failed: {failed}")


if __name__ == "__main__":
    main()
