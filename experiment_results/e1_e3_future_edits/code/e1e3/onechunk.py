"""The one-chunk tests of the full run: every start through all cells, with two action seeds.

A cell is a live view and a future. The clips and start states come from scenes/cells/MODEL (e1e3.clips); the start
states are rebuilt here and must look exactly the same. Besides the scripted futures every start has
  random      the plain clip plus a random change of its latents, as large as the moved target's
  own         the model's own future; own:target is the same with the target really moved
  putback     its own future put back, which must reproduce "own"
  roundtrip   its own future decoded to frames and encoded again; own:early, own:late, own:slow re-time those frames
LingBot-VA runs two chunks per cell. Its re-timed and round-trip futures are used in the second chunk only, so that all
of them start from the same state.

    python -m e1e3.onechunk --model fastwam
"""
import argparse
import time

import numpy as np

from .clips import timed
from .common import WORK, protocol, work_through, write_json, write_npz
from .gate import Pack, largest, lingbot_episode, same
from .models import LingBotDecoder, jolt, load, rms
from .scenes import FORMATS, Edits, parse, tasks_of
from .sim import CAMERAS, Scene

UNIMPORTANT = ("distractor", "table", "wall", "light")
EXACT = 0.001  # it is 0 if the GPU repeats every operation to the last bit
NINE = {None: None, "early": [0, 2, 4, 6, 8, 8, 8, 8, 8], "late": [0, 0, 0, 0, 0, 2, 4, 6, 8],
        "slow": [0, 0, 1, 1, 2, 2, 3, 3, 4]}  # frames of a nine-frame clip, as CL2 and CL3


def cells_of(meta):
    """{cell: (live view, future)} for the scripted futures this start has."""
    futures, lives = set(meta["futures"]), set(meta["lives"]) - set(meta["hidden"])
    out = {f"L{l}T{t}A{a}": (("plain", "target")[l], f"T{t}A{a}") for l in (0, 1) for t in (0, 1) for a in (0, 1)}
    for key in UNIMPORTANT:
        if key in futures and key in lives:
            out.update({f"{key}:O0F1": ("plain", key), f"{key}:O1F0": (key, "T0A0"), f"{key}:O1F1": (key, key)})
    for key in sorted(futures):
        if ":" in key and key.split(":")[0] not in meta["hidden"] or key in ("early", "late", "slow"):
            out[f"only:{key}"] = ("plain", key)
    out["only:random"] = ("plain", "random")
    return out


def scene_of(future):
    """The live view a future belongs to."""
    if future in ("T0A0", "T0A1", "random", "early", "late", "slow") or future.startswith("arm:"):
        return "plain"
    return "target" if future in ("T1A0", "T1A1") else future


class Start:
    """One start: the scene, its rebuilt start states, what the policy sees there, and the encoded clips."""

    def __init__(self, policy, tasks, proto, folder, name):
        self.policy, self.name = policy, name
        self.pack = Pack(folder / f"{name}.npz")
        self.meta = self.pack.meta
        if not self.meta["valid"]:
            return
        task_id, state = parse(name)
        self.scene = Scene(tasks[task_id][0], tasks[task_id][1][state], warmup=proto["warmup_steps"])
        try:
            self.rebuild(proto, task_id, state)
        except Exception:
            self.scene.close()
            raise

    def rebuild(self, proto, task_id, state):
        policy = self.policy
        edits = Edits(proto, self.scene, task_id, state)
        for key in ("target", "distractor"):
            if key in self.meta["lives"]:
                obj = self.meta["report"][key]["object"]
                edits.bases[key], _ = edits.moved(obj, np.array(self.meta["offsets"][key]))
                if edits.bases[key] is None:
                    raise RuntimeError(f"The {key} could not be moved again")
        self.looks = {key: edits.look(key, self.meta["strengths"][key]) for key in ("table", "wall", "light")
                      if key in self.meta["lives"]}
        self.bases, self.cameras, self.proprio, self.prepared = {}, {}, {}, {}
        for key, base in self.meta["bases"].items():
            self.bases[key] = edits.bases[base]
            got, self.proprio[key] = self.scene.observe(
                self.bases[key], {"live": (self.looks.get(key, {}), FORMATS[policy.form][0])})
            self.cameras[key] = got["live"]
            if not all(same(got["live"][c], self.pack[f"live:{key}/{policy.form}/{c}"]) for c in CAMERAS):
                raise RuntimeError(f"The '{key}' start looks different from the one the clips were made for")
            self.prepared[key] = policy.observe(got["live"], self.proprio[key], self.scene.instruction)
        self.videos = {key: policy.encode(self.pack.frames(f"future:{key}", policy.form))
                       for key in self.meta["futures"]}
        size = rms(self.videos["T1A1"], self.videos["T0A0"])
        self.videos["random"] = jolt(self.videos["T0A0"], size, 1000 * task_id + state)
        self.sizes = {key: {"all": rms(video, self.videos["T0A0"]), "frames": by_frame(video, self.videos["T0A0"])}
                      for key, video in self.videos.items() if key != "T0A0"}

    def follow(self, live, commands):
        """Execute a chunk from a start state."""
        run = self.scene.run(self.bases[live], commands)
        return run["eef"], float(np.linalg.norm(run["objects"] - run["objects"][:1], axis=-1).max())


def gap(one, two):
    """Largest difference between the actions of two calls (they go from -1 to 1)."""
    return float(np.abs(one.actions - two.actions).max())


def by_frame(a, b):
    """Size of the change per latent frame after the first."""
    return [float((a[:, :, i].float() - b[:, :, i].float()).pow(2).mean().sqrt()) for i in range(1, a.shape[2])]


def keep(arrays, seed, cell, eef, commands, video=None):
    """The path and commands of a cell. For the first seed also the video the model imagined itself, as latents: small
    enough to send back, and its video decoder can show it later."""
    arrays[f"{seed}/{cell}/eef"] = np.asarray(eef, np.float32)
    arrays[f"{seed}/{cell}/commands"] = np.asarray(commands, np.float32)
    if video is not None and seed == 0:
        arrays[f"{seed}/{cell}/video"] = video.detach().float().cpu().numpy().astype(np.float16)


# --- the models' own futures ------------------------------------------------------------------------------------------
def own_one_chunk(start, seed, arrays, checks, moved):
    """Fast-WAM and OpenWAM: own future, put back, round trip, and re-timed (OpenWAM)."""
    policy, live = start.policy, "plain"
    prepared, cameras, proprio = start.prepared[live], start.cameras[live], start.proprio[live]
    own = policy.run(prepared, seed)
    videos = {"own": policy.imagined(own)}
    wanted = [None] if policy.name == "fastwam" else list(NINE)
    if policy.name == "fastwam":
        again = {None: policy.own_encoded(own, cameras)}
        back = policy.run(prepared, seed, future=own.used)
    else:
        again = {key: policy.own_encoded(cameras, proprio, NINE[key]) for key in wanted}
        back = policy.run(prepared, seed, replay=own.used)
    checks["putback"].append(gap(back, own))
    runs = {"own": own, **{"roundtrip" if key is None else f"own:{key}": policy.run(prepared, seed, future=again[key])
                           for key in wanted}}
    for cell, run in runs.items():
        eef, moved[cell] = start.follow(live, run.commands)
        keep(arrays, seed, cell, eef, run.commands, videos.get(cell))
    run = policy.run(start.prepared["target"], seed)
    eef, moved["own:target"] = start.follow("target", run.commands)
    keep(arrays, seed, "own:target", eef, run.commands, policy.imagined(run))


def lingbot_own(start, seed, arrays, checks, moved):
    """LingBot-VA: its own first chunk, then the second chunk from that same state with its own future, that future put
    back, sent through its decoder and encoder, and re-timed."""
    import torch

    policy, scene, base = start.policy, start.scene, start.bases["plain"]
    prepared = start.prepared["plain"]
    policy.begin(prepared)
    decoder = LingBotDecoder(policy)
    first = policy.run(prepared, seed)
    wanted, seen, frames = {"live": ({}, FORMATS[policy.form][0])}, [], []
    scene.load(base.after)
    path = [scene.eef()]
    for command in first.commands:
        shot = {}
        scene.step(command, lambda: shot.update(scene.shots(wanted)))
        path.append(scene.eef())
        seen.append(policy.observe(shot["live"], scene.robot_state(), scene.instruction))
        frames.append(policy.adapter.prepare_observation(seen[-1]).image)
        policy.saw(seen[-1], command)
    middle = scene.save()
    decoder.follow(torch.cat([policy.model.init_latent, policy.encode_next(frames)], 2))
    own = policy.run(seen[-1], seed, chunk=1)
    imagined = decoder.decode(own.own)
    pool, count = [frames[-1].to(imagined[0]), *imagined], len(imagined)
    futures = {"putback": own.used, "roundtrip": policy.encode_next(imagined)}
    for key in ("early", "late", "slow"):
        futures[f"own:{key}"] = policy.encode_next([pool[i] for i in timed(key, count)[1:]])
    runs = {"own": own, **{key: policy.run(seen[-1], seed, future=value, chunk=1) for key, value in futures.items()}}
    checks["putback"].append(gap(runs.pop("putback"), own))
    videos = {"own": torch.cat([first.own, own.own], 2)}
    for cell, run in runs.items():
        scene.load(middle)
        eef, objects = list(path), [scene.object_positions()]
        for command in run.commands:
            scene.step(command)
            eef.append(scene.eef())
            objects.append(scene.object_positions())
        keep(arrays, seed, cell, np.stack(eef), np.concatenate([first.commands, run.commands]), videos.get(cell))
        moved[cell] = float(np.linalg.norm(np.stack(objects) - objects[0], axis=-1).max())
    eef, both, _ = lingbot_episode(policy, scene, start.bases["target"], start.prepared["target"], None, seed)
    keep(arrays, seed, "own:target", eef, np.concatenate([r.commands for r in both]),
         torch.cat([r.own for r in both], 2))


# --- one start --------------------------------------------------------------------------------------------------------
def run_start(policy, tasks, proto, folder, name, out):
    began = time.time()
    start = Start(policy, tasks, proto, folder, name)
    meta = {"unit": name, "model": policy.name, "task": start.meta["task"], "state": start.meta["state"]}
    if not start.meta["valid"]:
        write_json(out, {**meta, "skipped": start.meta.get("skipped", "not valid")})
        return
    try:
        cells, arrays, checks, moved = cells_of(start.meta), {}, {"putback": []}, {}
        clip_start = {}
        for seed in proto["seeds"]:
            for cell, (live, future) in cells.items():
                if policy.name == "lingbot_va":
                    eef, runs, _ = lingbot_episode(policy, start.scene, start.bases[live], start.prepared[live],
                                                   start.videos[future], seed, start.looks.get(live))
                    commands = np.concatenate([r.commands for r in runs])
                    anchor = policy.anchor(runs[0])
                else:
                    run = policy.run(start.prepared[live], seed, future=start.videos[future])
                    commands, anchor = run.commands, policy.anchor(run)
                    eef, moved[cell] = start.follow(live, commands)
                keep(arrays, seed, cell, eef, commands)
                clip_start[cell] = {"error": largest(start.videos[future][:, :, :1], anchor),
                                    "match": scene_of(future) == live}
            (lingbot_own if policy.name == "lingbot_va" else own_one_chunk)(start, seed, arrays, checks, moved)
        if max(checks["putback"]) > EXACT:
            raise RuntimeError(f"Putting the model's own future back changed its actions: {checks['putback']}")
        for key in start.meta["futures"]:
            arrays[f"script/{key}/eef"] = start.pack[f"script:{key}/eef"].astype(np.float32)
        arrays["side"] = np.array(start.meta["side"])
        meta.update(cells=list(cells), seeds=proto["seeds"], steps=sum(policy.chunks), checks=checks, moved=moved,
                    latent_change=start.sizes, clip_start=clip_start, strengths=start.meta["strengths"],
                    hidden=start.meta["hidden"], problems=start.meta["report"]["problems"],
                    missing=start.meta["missing"], distractor=start.meta["report"].get("distractor"),
                    response=responses(arrays, cells, proto["seeds"], sum(policy.chunks)),
                    seconds=time.time() - began)
        more = {key: arrays.pop(key) for key in list(arrays) if key.endswith(("/commands", "/video"))}
        write_npz(WORK / "results" / "cells_more" / policy.name / f"{name}.npz", more)  # these go into the large zip
        write_npz(out.with_suffix(".npz"), arrays)
        write_json(out, meta)
    finally:
        start.scene.close()


def responses(arrays, cells, seeds, steps):
    """A first look at the effects, in cm at the end of the chunk along the direction the target moved."""
    side = arrays["side"]
    path = lambda c: np.mean([arrays[f"{s}/{c}/eef"][:steps + 1] - arrays[f"{s}/{c}/eef"][0] for s in seeds], 0)
    end = {c: float(path(c)[steps][:2] @ side) for c in cells}
    pick = lambda t, a: np.mean([end[f"L{l}T{t}A{a}"] for l in (0, 1)])
    script = lambda c: arrays[f"script/{c}/eef"][steps]
    out = {"shown_cm": (script("T1A1") - script("T0A0"))[:2] @ side, "coherent_cm": pick(1, 1) - pick(0, 0),
           "target_cm": (pick(1, 1) + pick(1, 0) - pick(0, 1) - pick(0, 0)) / 2,
           "arm_cm": (pick(1, 1) + pick(0, 1) - pick(1, 0) - pick(0, 0)) / 2,
           "own_target_cm": float((path("own:target") - path("own"))[steps][:2] @ side)}
    base = path("L0T0A0")
    for key in UNIMPORTANT:
        if f"{key}:O1F1" in cells:
            out[f"{key}_path_cm"] = float(np.linalg.norm(path(f"{key}:O1F1") - base, axis=1).mean())
    out["random_path_cm"] = float(np.linalg.norm(path("only:random") - base, axis=1).mean())
    out["target_path_cm"] = float(np.linalg.norm(path("L0T1A1") - base, axis=1).mean())
    return {k: 100 * float(v) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--only", nargs="+", help="only these starts")
    args = parser.parse_args()
    proto = protocol()
    names, folder = args.only or proto["full"]["cells"][args.model], WORK / "results" / "cells" / args.model
    if all((folder / f"{n}.json").exists() for n in names):
        print("nothing left to do")
        return
    tasks, packs = tasks_of(proto), WORK / "scenes" / "cells" / args.model
    policy = load(args.model, WORK / "weights")
    failed = work_through([(n, n) for n in names], lambda n: folder / f"{n}.json",
                          lambda n, _: run_start(policy, tasks, proto, packs, n, folder / f"{n}.json"))
    if failed:
        raise SystemExit(f"{len(failed)} starts failed: {failed}")


if __name__ == "__main__":
    main()
