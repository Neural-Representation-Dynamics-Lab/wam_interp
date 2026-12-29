"""Does the changed look itself break the policy, or only that its video and its live view look different? Full episodes on
E7's LIBERO-Plus variants that change the look of a scene. At every call the motion of the video is the same in every
condition: the policy's own plan from the scene's normal look, carried out in the simulator. Only the look of the drawn video
and of the live view differ.

                      live view: changed    live view: normal
  video: changed      changed               live_normal
  video: normal       video_normal          normal

Part 5 ran it for Fast-WAM and OpenWAM on light and camera, part 6 (e1e3.rest) runs the rest.

    python -m e1e3.scripted --model fastwam
"""
import argparse
import json
import os
import time

import numpy as np

from .closedloop import SETTINGS, episode, small
from .common import WORK, protocol, work_through, write_json, write_npz
from .models import LingBotStream, load, observation, rms
from .scenes import tasks_of
from .sim import CAMERAS
from .success import PlanFuture, variants
from .views import NORMAL, note_path, open_pair, rows_of

CONDITIONS = {  # (look of the video, look of the live view)
    "changed": ({}, {}), "video_normal": (NORMAL, {}), "live_normal": ({}, NORMAL), "normal": (NORMAL, NORMAL)}
MODELS = ("fastwam", "openwam")


class ScriptedLook(PlanFuture):
    """A render of the plan that the policy makes from the normal look, drawn in the look ``video``.

    LingBot-VA remembers its episode. Its plan needs a memory in which everything looked normal, its actions one in which
    everything looked like the live view. Where these differ it has both, as in views.TwoViews, and both are told what was
    really done. Its clip continues the episode so far in the look ``video``."""

    def __init__(self, video, live, **more):
        # The episode loop also draws ``look``: the one of the two looks that is not the live view.
        super().__init__(look={} if live else NORMAL, **more)
        self.video, self.live = video, live
        self.planning = None  # LingBot-VA: its memory of the episode in the normal look, if the live view is the changed one

    def decide(self, policy, scene, seen, other, seed, call):
        if policy.name == "lingbot_va":
            return self.with_memory(policy, scene, seen, other, seed, call)
        views = {bool(self.live): seen, not self.live: observation(other, seen.state, seen.instruction)}  # {is it normal: what is seen}
        see = lambda x: policy.observe(x.cameras, x.state, x.instruction)
        own = policy.run(see(views[True]), seed)
        tick = time.perf_counter()
        draw = lambda look: policy.encode(self.clip(policy, scene, own.commands, views[bool(look)].cameras, seed, look, None))
        video = draw(self.video)
        if call == 0:  # how different do the two looks of the same motion look to the model?
            self.sizes = rms(video, draw({} if self.video else NORMAL))
        self.seconds.append(time.perf_counter() - tick)
        shown = policy.run(see(seen), seed, future=video)
        self.frames = []
        self.own.append(own.commands[:self.replan])
        self.shown.append(shown.commands[:self.replan])
        return shown.commands

    def with_memory(self, policy, scene, seen, other, seed, call):
        """The same for LingBot-VA, which reads every frame since its last call."""
        import torch

        other, extra = observation(other, seen.state, seen.instruction), {"chunk": call, "video_seed": seed}
        views = {bool(self.live): seen, not self.live: other}
        since = {bool(self.live): list(policy.adapter._frames), not self.live: policy.tensors(
            {c: np.stack([f[c] for f in self.frames]) for c in CAMERAS}) if self.frames else []}
        if self.live:
            own = policy.run(seen, seed, **extra)
        else:
            acting = policy.memory()
            if call == 0:
                policy.begin(other)
            else:
                self.planning["adapter"]["_frames"] = list(since[True])
                policy.recall(self.planning)
            own = policy.run(other, seed, **extra)
            self.planning = policy.memory()
            policy.recall(acting)
        tick = time.perf_counter()
        draw = lambda look: policy.tensors(self.clip(policy, scene, own.commands, views[bool(look)].cameras, seed, look, None))
        frames = draw(self.video)
        if call == 0:
            begin = lambda stream, frames: torch.cat([stream.follow(frames[:1]), stream.ahead(frames[1:])], 2)
            self.stream = LingBotStream(policy)
            video = begin(self.stream, frames)
            self.sizes = rms(video, begin(LingBotStream(policy), draw({} if self.video else NORMAL)))
        else:
            self.stream.follow(since[bool(self.video)])
            video = self.stream.ahead(frames[1:])
        self.seconds.append(time.perf_counter() - tick)
        shown = policy.run(seen, seed, future=video, **extra)
        if self.planning is not None:
            self.planning["adapter"]["_last_chunk"] = policy.adapter._last_chunk  # what is really done now
        self.frames = []
        self.own.append(own.commands[:self.replan])
        self.shown.append(shown.commands[:self.replan])
        return shown.commands


def kinds_of(proto, stage, model):
    """The kinds of change a model gets in this stage. In "scripted" (part 5) they are the same for its two models."""
    kinds = proto["more"][stage]["categories"]
    return kinds.get(model, []) if isinstance(kinds, dict) else kinds if model in MODELS else []


def episodes_of(proto, model, stage="scripted"):
    """[(name, condition, episode)], seed by seed, all conditions of an episode close together."""
    kinds = kinds_of(proto, stage, model)
    return [(f"{condition}/{row['name']}", condition, row) for row in rows_of(proto, model) if row["category"] in kinds
            for condition in CONDITIONS]


def run_episode(policy, proto, tasks, plus, name, condition, row, folder, limit=None):
    began, note = time.perf_counter(), json.loads(note_path(row["variant"]).read_text())
    if "error" in note:
        write_json(folder / f"{name}.json", {"model": policy.name, "condition": condition, "episode": row,
                                             "skipped": f"the scene cannot be used: {note['error']}"})
        return
    video, live = CONDITIONS[condition]
    scene, seed = open_pair(proto, tasks, plus, row, policy.name)
    try:
        summary, arrays = episode(policy, scene, scene.warm, seed, look=live, limit=limit,
                                  future=ScriptedLook(video, live, replan=SETTINGS[policy.name]["replan"]))
        summary.update({"model": policy.name, "condition": condition, "episode": row, "twin": scene.twin.apart,
                        "instruction": scene.instruction, "total_seconds": time.perf_counter() - began})
        write_npz(folder / f"{name}.npz", small(arrays))
        write_json(folder / f"{name}.json", summary)
        print(f"{policy.name} {name}: {'solved' if summary['success'] else 'not solved'} in {summary['steps']} steps, "
              f"{summary['total_seconds']:.0f} s", flush=True)
    finally:
        scene.close()


def main(stage="scripted"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-steps", type=int, default=40 if os.environ.get("E1E3_TINY") else None)
    args = parser.parse_args()
    proto, folder = protocol(), WORK / "results" / stage / args.model
    units = [(name, (condition, row)) for name, condition, row in episodes_of(proto, args.model, stage)]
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
