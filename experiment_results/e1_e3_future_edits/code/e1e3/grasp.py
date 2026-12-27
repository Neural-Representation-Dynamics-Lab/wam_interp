"""Grasps: does the policy take the mug on the side, and as deep, as its future shows?

Every start is just above the mug, with the wrist halfway between the two sides. Six cells, two action seeds:
  beside_deep, beside_shallow, opposite_deep, opposite_shallow   a scripted grasp as the future (one change at a time)
  own                                                            the policy's own future
  own:turned                                                     the same with the mug really turned by 180 degrees

    python -m e1e3.grasp --model fastwam
"""
import argparse
import time

import numpy as np

from .clips import GRASPS, RimGrasp, above_mug, open_scene
from .common import WORK, protocol, work_through, write_json, write_npz
from .gate import Pack, lingbot_episode, same
from .models import load, rms
from .scenes import FORMATS, Edits, parse, tasks_of
from .sim import CAMERAS, Track


def run_start(policy, tasks, proto, name, out):
    began = time.time()
    pack = Pack(WORK / "scenes" / "grasp" / f"{name}.npz")
    meta = {"unit": name, "model": policy.name, "task": pack.meta["task"], "state": pack.meta["state"]}
    if not pack.meta["valid"]:
        write_json(out, {**meta, "skipped": str(pack.meta["problems"])})
        return
    task_id, state = parse(name)
    scene = open_scene(proto, tasks, task_id, state)
    try:
        edits = Edits(proto, scene, task_id, state)
        target, bases, prepared = edits.target, {}, {}
        for key in pack.meta["lives"]:
            start = edits.bases["plain"] if key == "plain" else edits.moved(target, np.zeros(2), np.pi)[0]
            bases[key] = above_mug(scene, target, start.after)
            got, proprio = scene.observe(bases[key], {"live": ({}, FORMATS[policy.form][0])})
            if not all(same(got["live"][c], pack[f"live:{key}/{policy.form}/{c}"]) for c in CAMERAS):
                raise RuntimeError(f"The '{key}' start looks different from the one the clips were made for")
            prepared[key] = policy.observe(got["live"], proprio, scene.instruction)
        videos = {grasp: policy.encode(pack.frames(f"future:{grasp}", policy.form)) for grasp in GRASPS}
        cells = {**{grasp: ("plain", grasp) for grasp in GRASPS}, "own": ("plain", None)}
        if "turned" in bases:
            cells["own:turned"] = ("turned", None)
        arrays, held = {}, {}
        for seed in proto["seeds"]:
            for cell, (live, future) in cells.items():
                video = None if future is None else videos[future]
                if policy.name == "lingbot_va":
                    rows, runs, _ = lingbot_episode(policy, scene, bases[live], prepared[live], video, seed,
                                                    track=lambda: Track(scene))
                    commands = np.concatenate([r.commands for r in runs])
                else:
                    commands = policy.run(prepared[live], seed, future=video).commands
                    scene.load(bases[live].after)
                    track = Track(scene)
                    for command in commands:
                        scene.step(command)
                        track.add()
                    rows = track.arrays()
                held[f"{seed}/{cell}"] = bool(RimGrasp(scene, target, "beside_deep").script.holding(target))
                for key, value in {**rows, "commands": commands}.items():
                    arrays[f"{seed}/{cell}/{key}"] = value.astype(np.float32)
        for grasp in GRASPS:
            arrays[f"script/{grasp}/eef"] = pack[f"script:{grasp}/eef"].astype(np.float32)
            arrays[f"script/{grasp}/commands"] = pack[f"script:{grasp}/commands"].astype(np.float32)
        meta.update(cells=list(cells), seeds=proto["seeds"], steps=sum(policy.chunks), target=target, held=held,
                    objects=scene.objects, geometry=pack.meta["geometry"], scripts=pack.meta["scripts"],
                    latent_change={g: rms(videos[g], videos["beside_deep"]) for g in GRASPS[1:]},
                    side=sides(arrays, pack.meta, cells, proto["seeds"], sum(policy.chunks)),
                    seconds=time.time() - began)
        write_npz(out.with_suffix(".npz"), arrays)
        write_json(out, meta)
    finally:
        scene.close()


def sides(arrays, meta, cells, seeds, steps):
    """A first look: where the hand is when the fingers start to close (or at the end of the chunk if they do not), in
    degrees from the handle seen from above and in metres below the rim."""
    out = {}
    for prefix, names in [(f"{seed}/", cells) for seed in seeds] + [("script/", GRASPS)]:
        for cell in names:
            shape = meta["geometry"]["turned" if cell.endswith("turned") else "plain"]
            eef, grip = arrays[f"{prefix}{cell}/eef"][:steps + 1], arrays[f"{prefix}{cell}/commands"][:steps, 6]
            closing = np.flatnonzero(grip > 0)
            at = eef[closing[0]] if len(closing) else eef[-1]
            handle, off = np.array(shape["handle"]), at[:2] - np.array(shape["middle"])
            angle = np.degrees(np.arctan2(handle[0] * off[1] - handle[1] * off[0], handle @ off))
            out[f"{prefix}{cell}"] = {"closes_at": int(closing[0]) + 1 if len(closing) else None,
                                      "degrees": float(angle), "from_middle_m": float(np.linalg.norm(off)),
                                      "below_rim_m": float(shape["top"] - at[2])}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--only", nargs="+", help="only these starts")
    args = parser.parse_args()
    proto = protocol()
    names, folder = args.only or proto["full"]["grasp"][args.model], WORK / "results" / "grasp" / args.model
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
