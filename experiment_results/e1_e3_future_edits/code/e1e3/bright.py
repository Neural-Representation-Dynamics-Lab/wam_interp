"""Does a video hurt because it looks different from the live view, or because it looks more like the training scenes? Full
episodes of Fast-WAM on E7's 20 light variants, all of which are darker than the normal scene. The motion of the video is right
and the same in every condition (see e1e3.scripted). Only the brightness of the video and of the live view differ. One step of
brightness is what separates the variant from the normal scene, per camera.

                    video             live view
  matched           dark              dark
  brighter_video    one step up       dark              towards the training scenes: the failure that part 5 found
  darker_video      one step down     dark              the same mismatch, away from the training scenes
  darker_live       dark              one step down
  both_darker       one step down     one step down     no mismatch: is a darker picture simply harder to read?
  normal            normal            normal
  beyond_normal     one step up       normal            brighter than the live view, but away from the training scenes
  both_brighter     one step up       one step up       no mismatch: is a brighter picture simply harder to read?

    python -m e1e3.bright --model fastwam
"""
import argparse
import json
import os
import time

import numpy as np

from .closedloop import SETTINGS, episode, small
from .common import WORK, protocol, work_through, write_json, write_npz
from .models import load, rms
from .scenes import tasks_of
from .scripted import ScriptedLook
from .success import variants
from .views import NORMAL, note_path, open_pair, rows_of

CONDITIONS = {  # (the scene's look, steps of brightness for the video, for the live view)
    "matched": ({}, 0, 0), "brighter_video": ({}, 1, 0), "darker_video": ({}, -1, 0), "darker_live": ({}, 0, -1),
    "both_darker": ({}, -1, -1), "normal": (NORMAL, 0, 0), "beyond_normal": (NORMAL, 1, 0), "both_brighter": (NORMAL, 1, 1)}
MOST = 0.4  # no step is larger than from 100% to 40%


def step_of(dark, normal):
    """{camera: brightness of the dark picture as a share of the normal one}"""
    return {c: float(np.clip(dark[c].mean(dtype=np.float64) / normal[c].mean(dtype=np.float64), MOST, 1.0)) for c in dark}


def lit(images, step, by):
    """The pictures ``by`` steps of brightness up (+1) or down (-1)."""
    if not by:
        return images
    return {c: np.clip(np.rint(images[c] * step[c] ** -by), 0, 255).astype(np.uint8) for c in images}


class Brightness(ScriptedLook):
    """The policy's plan from the normal look, drawn in ``look``. Then the brightness of the video and of the live view is changed."""

    def __init__(self, look, video, live, **more):
        super().__init__(look, look, **more)
        self.by, self.step, self.notes = (video, live), None, {}

    def decide(self, policy, scene, seen, other, seed, call):
        views = {bool(self.live): seen.cameras, not self.live: other}  # {is it normal: what is seen}
        if call == 0:
            self.step = step_of(views[False], views[True])
        see = lambda cameras: policy.observe(cameras, seen.state, seen.instruction)
        own = policy.run(see(views[True]), seed)
        tick = time.perf_counter()
        plain = self.clip(policy, scene, own.commands, seen.cameras, seed, self.video, None)
        clip, live = lit(plain, self.step, self.by[0]), lit(seen.cameras, self.step, self.by[1])
        video = policy.encode(clip)
        if call == 0:
            self.sizes = rms(video, policy.encode(plain))
            self.notes = {"step": self.step, "video": {c: float(clip[c].mean()) for c in clip},
                          "live": {c: float(live[c].mean()) for c in live},
                          "white_or_black": {c: float(((clip[c] == 255) | (clip[c] == 0)).mean()) for c in clip}}
        self.seconds.append(time.perf_counter() - tick)
        shown = policy.run(see(live), seed, future=video)
        self.frames = []
        self.own.append(own.commands[:self.replan])
        self.shown.append(shown.commands[:self.replan])
        return shown.commands

    def report(self):
        return {**super().report(), "brightness": self.notes}


def episodes_of(proto, model):
    """[(name, condition, episode)], seed by seed, all conditions of an episode close together."""
    if model not in proto["more"]["bright"]["models"]:
        return []
    return [(f"{condition}/{row['name']}", condition, row) for row in rows_of(proto, model)
            if row["category"] == "Light Conditions" for condition in CONDITIONS]


def run_episode(policy, proto, tasks, plus, name, condition, row, folder, limit=None):
    began, note = time.perf_counter(), json.loads(note_path(row["variant"]).read_text())
    if "error" in note:
        write_json(folder / f"{name}.json", {"model": policy.name, "condition": condition, "episode": row,
                                             "skipped": f"the scene cannot be used: {note['error']}"})
        return
    look, video, live = CONDITIONS[condition]
    scene, seed = open_pair(proto, tasks, plus, row, policy.name)
    try:
        summary, arrays = episode(policy, scene, scene.warm, seed, look=look, limit=limit,
                                  future=Brightness(look, video, live, replan=SETTINGS[policy.name]["replan"]))
        summary.update({"model": policy.name, "condition": condition, "episode": row, "twin": scene.twin.apart,
                        "instruction": scene.instruction, "total_seconds": time.perf_counter() - began})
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
    proto, folder = protocol(), WORK / "results" / "bright" / args.model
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
