"""Competence: full episodes with the policy's own future while the real scene is changed. A property can only tell us
something about the imagined future if the policy handles it in reality.

  plain        the normal scene
  target       the target is really moved 3 cm sideways (as in the one-chunk tests)
  distractor   an object the task never uses is really moved 3 cm
  table, wall  the surface is really tinted, light: all lights are really dimmed (strengths of the one-chunk tests)
  turned       the mug is really turned by 180 degrees (tasks 4, 6 and 9): does the policy grasp it on the other side?

Every episode starts from the same state as the one-chunk tests, so its first steps can be compared with them.

    python -m e1e3.competence --model fastwam
"""
import argparse
import os
import time

import numpy as np

from .clips import mug_geometry, open_scene, strengths_of
from .closedloop import episode, episode_seed, small
from .common import WORK, protocol, work_through, write_json, write_npz
from .models import load
from .scenes import Edits, parse, tasks_of


def conditions(proto, name):
    task_id, _ = parse(name)
    out = ["plain", "target", "table", "wall", "light"]
    row = proto["full"]["starts"][name]
    out += [condition for key, condition in (("distractor", "distractor"), ("mug_turns", "turned")) if row.get(key)]
    return out


def run_episode(policy, proto, tasks, name, condition, folder, limit=None):
    began = time.perf_counter()
    task_id, state = parse(name)
    scene = open_scene(proto, tasks, task_id, state)
    try:
        edits, look = Edits(proto, scene, task_id, state), {}
        edits.again(proto["full"]["starts"][name])
        base = edits.bases["plain"]
        change = {"side": (edits.side * edits.sign).tolist(), "target": edits.target}
        if condition in ("target", "distractor"):
            base, change["moved"] = edits.bases[condition], edits.report[condition]
        elif condition == "turned":
            base, change["moved"] = edits.moved(edits.target, np.zeros(2), np.pi)
            if base is None:
                raise RuntimeError("The mug cannot be turned here")
        elif condition != "plain":
            strength = strengths_of(policy.name, task_id)[condition]
            look, change["strength"] = edits.look(condition, strength), strength
        scene.load(base.after)
        if proto["full"]["starts"][name].get("mug_turns"):  # to read off on which side the mug is taken
            change["geometry"] = mug_geometry(scene, edits.target)
        summary, arrays = episode(policy, scene, base, episode_seed(42, task_id, state), look=look, limit=limit)
        summary.update({"unit": name, "task": task_id, "state": state, "model": policy.name, "condition": condition,
                        "change": change, "total_seconds": time.perf_counter() - began})
        write_npz(folder / condition / f"{name}.npz", small(arrays))
        write_json(folder / condition / f"{name}.json", summary)
        print(f"{policy.name} {condition} {name}: {'solved' if summary['success'] else 'not solved'} in "
              f"{summary['steps']} steps, {summary['total_seconds']:.0f} s", flush=True)
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-steps", type=int, default=30 if os.environ.get("E1E3_TINY") else None)
    args = parser.parse_args()
    proto, folder = protocol(), WORK / "results" / "competence" / args.model
    units = [(f"{condition}/{name}", (name, condition)) for name in proto["full"]["competence"][args.model]
             for condition in conditions(proto, name)]
    if all((folder / f"{n}.json").exists() for n, _ in units):
        print("nothing left to do")
        return
    tasks = tasks_of(proto)
    policy = load(args.model, WORK / "weights")
    failed = work_through(units, lambda n: folder / f"{n}.json", lambda n, unit: run_episode(
        policy, proto, tasks, *unit, folder, args.max_steps))
    if failed:
        raise SystemExit(f"{len(failed)} episodes failed: {failed[:20]}")


if __name__ == "__main__":
    main()
