"""One-chunk tests: what the policy does when the observation and the imagined future are changed separately.

Each cell is (live scene, future): the 8 target cells L x T x A, and a 2 x 2 for every other property. In the smoke
test this runs on two starts per model, to check that every cell is wired correctly on the real weights.

    python -m e1e3.cells --model fastwam --set smoke_cells
"""
import argparse
import time

import numpy as np

from .common import WORK, protocol, work_through, write_json, write_npz
from .gate import Pack, largest, lingbot_episode, same
from .models import load, rms
from .scenes import FORMATS, Edits, parse, tasks_of
from .sim import CAMERAS, Scene


def cells_of(meta):
    """{cell: (live, future)} for the edits this start has."""
    out = {f"L{l}T{t}A{a}": (("plain", "target")[l], f"T{t}A{a}") for l in (0, 1) for t in (0, 1) for a in (0, 1)}
    for key in ("distractor", "table", "wall", "light"):
        if key in meta["futures"]:
            out.update({f"{key}:O0F1": ("plain", key), f"{key}:O1F0": (key, "T0A0"), f"{key}:O1F1": (key, key)})
    return out


def run_start(policy, tasks, proto, folder, name, out, seeds):
    pack = Pack(folder / f"{name}.npz")
    meta = {"unit": name, "model": policy.name, "task": pack.meta["task"], "state": pack.meta["state"]}
    if not pack.meta["valid"]:
        write_json(out, {**meta, "skipped": pack.meta.get("skipped", "not valid")})
        return
    task_id, state = parse(name)
    resolution = FORMATS[policy.form][0]
    scene = Scene(tasks[task_id][0], tasks[task_id][1][state], warmup=proto["warmup_steps"])
    try:
        # Rebuild the start states the clips were made from, and check that they are the same.
        edits = Edits(proto, scene, task_id, state)
        for key in ("target", "distractor"):
            if pack.meta["bases"].get(key) == key:
                obj = pack.meta["report"][key]["object"]
                edits.bases[key], _ = edits.moved(obj, np.array(pack.meta["offsets"][key]))
                if edits.bases[key] is None:
                    raise RuntimeError(f"The {key} could not be moved again")
        strengths = pack.meta["strengths"]
        looks = {key: edits.look(key, value) for key, value in strengths.items()}
        prepared, bases = {}, {}
        for key, base in pack.meta["bases"].items():
            bases[key] = edits.bases[base]
            got, proprio = scene.observe(bases[key], {"live": (looks.get(key, {}), resolution)})
            if not all(same(got["live"][c], pack[f"live:{key}/{policy.form}/{c}"]) for c in CAMERAS):
                raise RuntimeError(f"The '{key}' start looks different from the one the clips were made for")
            prepared[key] = policy.observe(got["live"], proprio, scene.instruction)
        videos = {key: policy.encode(pack.frames(f"future:{key}", policy.form)) for key in pack.meta["futures"]}
        meta["latent_change"] = {key: rms(video, videos["T0A0"]) for key, video in videos.items() if key != "T0A0"}
        arrays, seconds, meta["clip_start"], cells = {}, [], {}, cells_of(pack.meta)
        for cell, (view, future) in cells.items():
            for seed in seeds:
                began = time.perf_counter()
                if policy.name == "lingbot_va":
                    eef, runs, _ = lingbot_episode(policy, scene, bases[view], prepared[view], videos[future], seed,
                                                   looks.get(view))
                    commands, anchor = np.concatenate([r.commands for r in runs]), policy.anchor(runs[0])
                    seconds.append(time.perf_counter() - began)
                else:
                    run = policy.run(prepared[view], seed, future=videos[future])
                    seconds.append(time.perf_counter() - began)
                    commands, anchor = run.commands, policy.anchor(run)
                    eef = scene.run(bases[view], commands)["eef"]
                arrays[f"{seed}/{cell}/eef"], arrays[f"{seed}/{cell}/commands"] = eef, commands
            # The clip's own first frame against what the policy observes: ~0 when the scenes match, large otherwise.
            meta["clip_start"][cell] = {"error": largest(videos[future][:, :, :1], anchor),
                                        "match": scene_of(future) == view}
        for key in ("T0A0", "T0A1", "T1A0", "T1A1"):
            arrays[f"script/{key}/eef"] = pack[f"script:{key}/eef"]
        arrays["side"] = np.array(pack.meta["side"])
        meta["seconds"], meta["cells"], meta["seeds"] = seconds, list(cells), list(seeds)
        meta["response"] = responses(arrays, cells, seeds, sum(policy.chunks))
        write_npz(out.with_suffix(".npz"), arrays)
        write_json(out, meta)
    finally:
        scene.close()


def scene_of(future):
    """The live scene a future belongs to."""
    return {"T0A0": "plain", "T0A1": "plain", "T1A0": "target", "T1A1": "target"}.get(future, future)


def responses(arrays, cells, seeds, steps):
    """First look at the effects (cm at the end of the chunk, along the direction the target moved)."""
    side = arrays["side"]
    end = {c: np.mean([(arrays[f"{s}/{c}/eef"][steps] - arrays[f"{s}/{c}/eef"][0])[:2] @ side for s in seeds])
           for c in cells}
    path = {c: np.mean([arrays[f"{s}/{c}/eef"][:steps + 1] - arrays[f"{s}/{c}/eef"][0] for s in seeds], 0) for c in cells}
    pick = lambda t, a: np.mean([end[f"L{l}T{t}A{a}"] for l in (0, 1)])
    shown = (arrays["script/T1A1/eef"][steps] - arrays["script/T0A0/eef"][steps])[:2] @ side
    out = {"shown_cm": 100 * shown,
           "coherent_cm": 100 * (pick(1, 1) - pick(0, 0)),
           "target_cm": 100 * (pick(1, 1) + pick(1, 0) - pick(0, 1) - pick(0, 0)) / 2,
           "arm_cm": 100 * (pick(1, 1) + pick(0, 1) - pick(1, 0) - pick(0, 0)) / 2}
    for key in ("distractor", "table", "wall", "light"):
        if f"{key}:O1F1" in cells:
            out[f"{key}_mean_path_cm"] = 100 * float(np.linalg.norm(path[f"{key}:O1F1"] - path["L0T0A0"], axis=1).mean())
    return {k: float(v) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--set", required=True, help="which list of starts in protocol.json's edits")
    parser.add_argument("--packs", default="smoke", help="folder of clip packs under scenes/")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    proto = protocol()
    names, folder = proto["edits"][args.set], WORK / "results" / args.set / args.model
    if all((folder / f"{n}.json").exists() for n in names):
        print("nothing left to do")
        return
    tasks, packs = tasks_of(proto), WORK / "scenes" / args.packs
    policy = load(args.model, WORK / "weights")
    failed = work_through([(n, n) for n in names], lambda n: folder / f"{n}.json",
                          lambda n, _: run_start(policy, tasks, proto, packs, n, folder / f"{n}.json", args.seeds))
    if failed:
        raise SystemExit(f"{len(failed)} starts failed: {failed}")


if __name__ == "__main__":
    main()
