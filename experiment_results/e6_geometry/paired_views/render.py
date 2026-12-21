"""Re-render two saved ending instants and their t-4 contexts with both scene appearances.

Only use private captures verified against their original receipts. No policy, simulation
step, learned weights or editing of rendered images is involved in the intervention.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cohorts import POLICIES, digest, load, require
from samples import image

OFFSETS = np.array([5, 4, 1, 0])


def model_view(model, frame):
    """Reuse the pinned capture transforms at the original input sizes."""
    import torch
    from wam_interp.experiments.corr_capture import FasterwamImagery, LingbotImagery
    from wam_interp.experiments.corr_capture_extra import LongwamImagery, OpenwamImagery
    from wam_interp.experiments.corr_capture_fastwam import FastwamImagery

    if model == "lingbot_va":
        return LingbotImagery.view(frame)
    if model == "openwam":
        return OpenwamImagery.view(SimpleNamespace(head=OpenwamImagery.head), frame)
    spec = [dict(shape=(3, 224, 224))]
    selector = SimpleNamespace(
        adapter=SimpleNamespace(
            model=SimpleNamespace(torch_dtype=torch.bfloat16),
            image_meta=spec,
            transforms=SimpleNamespace(image_meta=spec),
        )
    )
    view = {"longwam_idm": LongwamImagery, "fastwam_idm": FastwamImagery, "fasterwam": FasterwamImagery}[
        model
    ]
    return view.view(selector, frame)


def read_case(roots, row):
    folder = Path(roots[row["panel"]]) / "runs" / row["case"]
    receipt = folder / "check.json"
    require(digest(receipt) == row["check"], "Wrong episode")
    for f, h in load(receipt)["sha256"].items():
        require(digest(folder / f) == h, "Changed capture")
    source = folder / row["archive"]
    meta = load(source.with_suffix(".json"))
    require(meta["base"] == row["task"] and meta["effective_seed"] == row["seed"], "Scenario mismatch")
    with np.load(source, allow_pickle=False) as f:
        at = len(f["pred"]) - 1 - OFFSETS
        states, xyz, eef, truth = (f[k][at] for k in ("sim_state", "obj_pos", "eef_pos", "pred"))
    require(not truth[:-1].all(1).any() and truth[-1].all() == meta["success"], "Wrong success time")
    with np.load(folder / "observed.npz", allow_pickle=True) as f:
        obs = dict(zip(f["t"], f["front"], strict=True))
    rgb = np.stack([image(obs[j], meta["camera"]) for j in at])
    return meta, states, xyz, eef, truth, rgb


def render_one(folder, env, row, res, roots):
    import mujoco
    from measurement_clock import restore_measurements
    from robosuite import macros
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
    from wam_interp.experiments.corr_capture import jpg, camera

    meta, states, xyz, eef, truth, actual = read_case(roots, row)
    core = env.env
    goals = core.parsed_problem["goal_state"]
    require(
        [s.strip("()").split() for s in meta["predicates"]] == [list(g) for g in goals], "Goal mismatch"
    )

    def labels():
        return [bool(core._eval_predicate(g)) for g in goals]

    pos, hand, raw, cached, frames = [], [], [], [], []
    shown, coordinates = [], []
    model = env.sim.model._model
    step = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
    for t, state in enumerate(states):
        # Forwarding the integrated state is the gr3/frames.py preds convention.
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        raw.append(labels())
        points, _ = restore_measurements(env, state, meta["objects"], cached=True)
        pos.append(np.abs(points - xyz[t]).max())
        cached.append(labels())
        # The camera sensor and the predicate cache are sampled at different substeps.
        # Rewind two position increments with the available velocity for the
        # image only. This approximates the sensor pose. Never relabel from it.
        before = env.sim.data.qpos.copy()
        mujoco.mj_integratePos(model, before, env.sim.data.qvel, -2 * float(model.opt.timestep))
        env.sim.data.qpos[:] = before
        env.sim.forward()
        grip = env.sim.data.site_xpos[core.robots[0].eef_site_id].copy()
        hand.append(np.abs(grip - eef[t]).max())
        objects = [core.object_states_dict[n].get_geom_state()["pos"].copy() for n in meta["objects"]]
        shown.append(np.stack([grip, *objects]))
        coordinates.append(before)
        pixels = env.sim.render(camera_name="agentview", width=res, height=res)[::step]
        frame = model_view(row["model"], pixels)
        cam = camera(env, frame.shape[0])
        require(
            cam["flip"] == meta["camera"]["flip"] and cam["W"] == meta["camera"]["W"], "Wrong orientation"
        )
        frames.append(image(jpg(frame), cam))
    rendered = np.stack(frames)
    err = np.abs(rendered.astype(float) - actual)
    out = dict(
        frames=rendered,
        original=actual,
        position=np.array(pos),
        hand=np.array(hand),
        shown=np.stack(shown),
        coordinates=np.stack(coordinates),
        truth=truth,
        forward=np.array(raw),
        cached=np.array(cached),
        receipt=row["check"],
        source=digest(Path(__file__)),
        offsets=OFFSETS,
    )
    tmp = folder.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **out)
    os.replace(tmp, folder)
    print(
        folder.stem,
        row["model"],
        row["suite"],
        "xyz",
        round(max(pos), 9),
        "eef",
        round(max(hand), 9),
        "pred",
        int(np.sum(truth != cached)),
        "pixel mae",
        np.round(err.mean((1, 2, 3)), 3).tolist(),
        flush=True,
    )


def main(args):
    import corr2_capture as cc
    from corr2 import vlm
    from wam_interp.evaluations.LIBERO.environment import create_libero_environment

    index = args.manifest / "index.json"
    require(load(args.manifest / "support.json")["index"] == digest(index), "Changed manifest")
    rows = load(index)
    roots = load(args.manifest / "roots.json")
    groups = {}
    for i, r in enumerate(rows):
        if r["split"] != "prospective" or (args.first and (r["task"] or r["slot"])):
            continue
        res = cc.PROTOCOL[r["model"]]["camera_resolution"]
        groups.setdefault((r["task"], r["slot"], res), []).append((i, r))
    suite = (
        cc._get_suite("libero_10")
        if args.suite == "idb"
        else cc.identify_benchmark(cc.LiberoPlusEvalConfig(task_suite_name="libero_10", task_ids=None))[0]
    )
    dest = args.out / args.suite
    dest.mkdir(parents=True, exist_ok=True)
    require(sum(map(len, groups.values())) == (10 if args.first else 300), "Capture count")
    for (task, _slot, res), entries in sorted(groups.items()):
        require(
            len({r["start"] for _, r in entries}) == len({r["seed"] for _, r in entries}) == 1, "Pairing"
        )
        expect = {m for m in POLICIES if cc.PROTOCOL[m]["camera_resolution"] == res}
        for domain in ("idb", "ood"):
            require(
                sorted(r["model"] for _, r in entries if r["suite"] == domain) == sorted(expect), "Coverage"
            )
        tids = {r["task_index"] for _, r in entries if r["suite"] == args.suite}
        require(len(tids) == 1, "Variant mismatch")
        tid = tids.pop()
        ref = suite.get_task(tid)
        require(ref.name.startswith(vlm.TASKS[task]), "Unexpected task")
        ready = []
        for i, r in entries:
            f = dest / f"{i:05d}.npz"
            if f.exists():
                with np.load(f, allow_pickle=False) as z:
                    require(
                        z["receipt"] == r["check"] and z["source"] == digest(Path(__file__)), "Stale render"
                    )
            else:
                ready.append((f, r))
        if not ready:
            continue
        env = create_libero_environment(ref, res, entries[0][1]["seed"])
        try:
            env.reset()
            core = env.env
            core.visualize(vis_settings={k: False for k in core._visualizations})
            for path, row in ready:
                render_one(path, env, row, res, roots)
        finally:
            env.close()
            del env
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("idb", "ood"), required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first", action="store_true")
    main(p.parse_args())
