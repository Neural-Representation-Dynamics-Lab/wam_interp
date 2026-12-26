"""Smoke test, model part: does each policy still give the known result through our own code path?

For every start of E7's scripted pairs, and two action seeds: the policy's own chunk, and the call with the video of a
scripted reach to object A, then to object B. For the first seed also the same call again, and the same call with the
policy's own video put back. Each chunk is executed from the exact start state. The follow score is how far apart the
two executed chunks end, as a share of how far apart the two scripted reaches end.

    python -m e1e3.gate --model fastwam
"""
import argparse
import json
import time

import numpy as np

from .common import WORK, protocol, work_through, write_json, write_npz
from .models import load
from .scenes import FORMATS, parse, tasks_of
from .sim import CAMERAS, Scene

TWO_CHUNK_STARTS = ("t0_s0", "t1_s0", "t4_s0", "t5_s1", "t6_s0", "t7_s0")  # LingBot-VA: also run the next chunk


class Pack:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.arrays = {key: data[key] for key in data.files}
        self.meta = json.loads(str(self.arrays.pop("meta")))

    def __getitem__(self, key):
        return self.arrays[key]

    def frames(self, name, form):
        return {camera: self.arrays[f"{name}/{form}/{camera}"] for camera in CAMERAS}

    def proprio(self, prefix="proprio"):
        return {key.split("/")[-1]: value for key, value in self.arrays.items() if key.startswith(prefix + "/")}


def same(a, b):
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def timed(run, *args, **kwargs):
    began = time.perf_counter()
    out = run(*args, **kwargs)
    return out, time.perf_counter() - began


def putback(policy, own):
    """Options that show the policy exactly what its action head read before."""
    return {"replay": own.used} if policy.name == "openwam" else {"future": own.used}


def largest(a, b):
    return float((a.float().cpu() - b.float().cpu()).abs().max())


def run_start(policy, tasks, proto, name, out):
    import torch

    pack = Pack(WORK / "scenes" / "follow" / f"{name}.npz")
    meta = {**pack.meta, "model": policy.name}
    if not pack.meta["valid"]:
        write_json(out, {**meta, "skipped": "scripted reach not valid"})
        return
    task_id, state = parse(name)
    resolution = FORMATS[policy.form][0]
    scene = Scene(tasks[task_id][0], tasks[task_id][1][state], warmup=proto["warmup_steps"])
    try:
        got, proprio = scene.observe(scene.warm, {"live": ({}, resolution)})
        cameras = got["live"]
        if not all(same(cameras[c], pack[f"live/{policy.form}/{c}"]) for c in CAMERAS) or not all(
                same(proprio[k], v) for k, v in pack.proprio().items()):
            raise RuntimeError("The start looks different from the one the clips were made for")
        prepared = policy.observe(cameras, proprio, scene.instruction)
        if policy.name == "lingbot_va":
            policy.begin(prepared)
        labels, first = pack.meta["labels"], policy.chunks[0]
        videos, meta["encode_seconds"] = {}, []
        for label in labels:
            encoded, seconds = timed(policy.encode, pack.frames(label, policy.form))
            videos[label] = encoded
            meta["encode_seconds"].append(seconds)
        shown = {label: policy.chunk_of(v, 0) if policy.name == "lingbot_va" else v for label, v in videos.items()}
        arrays, seconds, checks = {}, [], {"repeat": [], "put_back": [], "anchor_error": []}
        axis, scripted = pack["axis"], pack["scripted_separation_m"]
        for seed in proto["seeds"]:
            own, took = timed(policy.run, prepared, seed)
            seconds.append(took)
            if seed == proto["seeds"][0]:
                checks["repeat"].append(same(policy.run(prepared, seed).actions, own.actions))
                checks["put_back"].append(same(policy.run(prepared, seed, **putback(policy, own)).actions,
                                               own.actions))
            runs = {"own": own}
            for label in labels:
                runs[label], took = timed(policy.run, prepared, seed, future=shown[label])
                seconds.append(took)
                checks["anchor_error"].append(largest(videos[label][:, :, :1], policy.anchor(own)))
            for key, run in runs.items():
                arrays[f"{seed}/{key}/eef"] = scene.run(scene.warm, run.commands)["eef"]
                arrays[f"{seed}/{key}/commands"] = run.commands
        apart = [(arrays[f"{s}/{labels[1]}/eef"][:, :2] - arrays[f"{s}/{labels[0]}/eef"][:, :2]) @ axis
                 for s in proto["seeds"]]
        meta.update(checks=checks, seconds=seconds, steps=first,
                    separation_m=[float(a[first]) for a in apart], scripted_m=float(scripted[first]),
                    follow=float(np.mean([a[first] for a in apart]) / scripted[first]))
        if policy.name == "lingbot_va" and name in TWO_CHUNK_STARTS:
            meta["two_chunks"] = two_chunks(policy, scene, prepared, videos, labels, axis, scripted, arrays)
        if torch.cuda.is_available():
            meta["gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
        write_npz(out.with_suffix(".npz"), arrays)
        write_json(out, meta)
    finally:
        scene.close()


def lingbot_episode(policy, scene, base, prepared, latents, seed, look=None, track=None):
    """LingBot-VA's first two chunks from a base with the video given in both (None: its own) -> (eef [29, 3], runs,
    observations). ``track`` (a function returning a sim.Track) also records everything else that moves."""
    chunk = lambda i: None if latents is None else policy.chunk_of(latents, i)
    policy.begin(prepared)
    first = policy.run(prepared, seed, future=chunk(0), chunk=0)
    wanted, seen = {"live": (look or {}, FORMATS[policy.form][0])}, []
    scene.load(base.after)
    eef, rows = [scene.eef()], track() if track else None
    for command in first.commands:
        shot = {}
        scene.step(command, lambda: shot.update(scene.shots(wanted)))
        eef.append(scene.eef())
        if track:
            rows.add()
        seen.append(policy.observe(shot["live"], scene.robot_state(), scene.instruction))
        policy.saw(seen[-1], command)
    second = policy.run(seen[-1], seed, future=chunk(1), chunk=1)
    for command in second.commands:
        scene.step(command)
        eef.append(scene.eef())
        if track:
            rows.add()
    return rows.arrays() if track else np.stack(eef), (first, second), seen


def two_chunks(policy, scene, prepared, videos, labels, axis, scripted, arrays):
    """The test LingBot-VA needs for small changes: two chunks in a row (28 steps), the video given in both."""
    out, ends = {}, {}
    for label in labels:
        eef, _, _ = lingbot_episode(policy, scene, scene.warm, prepared, videos[label], 0)
        arrays[f"two/{label}/eef"] = eef
        ends[label] = (eef[:, :2] - eef[0, :2]) @ axis
    steps = sum(policy.chunks)
    out["follow"] = float((ends[labels[1]][steps] - ends[labels[0]][steps]) / scripted[steps])
    _, (_, own), seen = lingbot_episode(policy, scene, scene.warm, prepared, None, 0)
    out["put_back_second"] = same(policy.run(seen[-1], 0, future=own.used, chunk=1).actions, own.actions)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--starts", nargs="+", help="only these (default: all of the gate's starts)")
    args = parser.parse_args()
    proto, folder = protocol(), WORK / "results" / "gate" / args.model
    names = args.starts or proto["follow"]["starts"]
    if all((folder / f"{n}.json").exists() for n in names):
        print("nothing left to do")
        return
    tasks = tasks_of(proto)
    began = time.time()
    policy = load(args.model, WORK / "weights")
    print(f"{args.model} loaded in {time.time() - began:.0f} s", flush=True)
    failed = work_through([(n, n) for n in names], lambda n: folder / f"{n}.json",
                          lambda n, _: run_start(policy, tasks, proto, n, folder / f"{n}.json"))
    if failed:
        raise SystemExit(f"{len(failed)} starts failed: {failed}")


if __name__ == "__main__":
    main()
