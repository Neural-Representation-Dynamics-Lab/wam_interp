"""GR4 data: chosen steps of each held-out (start in data.TEST_STATES) successful rollout, rendered twice from the saved
simulator states: the full agentview frame (as gr3/frames.py) and a crop around the goal objects, rendered at CROP_PX
and resized to --size. The crop box is fixed per rollout: the goal objects' positions at the last step (where they
end up), projected into the camera, padded by PAD and made square. Successful: the goal holds at the last step (--runs, rollouts
that stop at success) or at any step (--tails, rollouts run on past success by cl_timing.py --tail).

Steps: --steps coarse renders pass 1's steps (twopass.coarse) and the success step s and s - 1 (the hardq baseline), full
frames only;
--steps FILE renders the steps a JSON {rollout: [steps]} lists (pass 2's windows), and skips rollouts it does not name.
Writes one npz per rollout to --out: steps [N], full [N], crop [N] (JPEG bytes), box (row0, col0, side) at CROP_PX,
pred_all bool [T + 1, P], predicates [P], task, state, seed, run, policy, tail.
--check instead replays the first rollout of each task from its first state and saved actions (largest state
difference per step) and writes each one's first and last frame at CROP_PX with the box drawn, to --out.

    python scripts/gr3/dense.py --out OUT --size 224 --steps coarse|FILE [--shard I N] [--check] [--runs RUN_DIR...] \\
        [--tails RUN_DIR...]
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import e7_future_ablation as e7
from gr3.data import TEST_STATES
from gr3.frames import NAME, policy, preds, render
from gr3.twopass import CROP_PX, coarse, square
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment

def goal_objects(env):
    """Every object or region named in the goal predicates, e.g. (On moka_pot_1 flat_stove_1_cook_region)."""
    return sorted({a for s in env.env.parsed_problem["goal_state"] for a in s[1:]})


def points(env, state, names):
    e = env.env
    e.sim.set_state_from_flattened(state)
    e.sim.forward()
    return np.stack([e.object_states_dict[n].get_geom_state()["pos"] for n in names])  # [K, 3]


def project(env, xyz):
    """World points [K, 3] -> (row, col) [K, 2] at CROP_PX, in the upright image (the extrinsics already turn the OpenGL
    camera axes into image axes)."""
    from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
    M = get_camera_transform_matrix(env.env.sim, "agentview", CROP_PX, CROP_PX)
    return project_points_from_world_to_camera(xyz, M, CROP_PX, CROP_PX).astype(float)


def big(env, state):
    env.regenerate_obs_from_state(state)  # as render(): also refreshes state-driven visuals (stove flames)
    return np.ascontiguousarray(env.env.sim.render(camera_name="agentview", width=CROP_PX, height=CROP_PX)[::-1])


def jpeg(img, size):
    buf = io.BytesIO()
    img.resize((size, size), Image.Resampling.BICUBIC).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def crop(env, state, box, size):
    r0, c0, side = box
    return jpeg(Image.fromarray(big(env, state)).crop((c0, r0, c0 + side, r0 + side)), size)


def check(env, f, out):
    """Replay from the first state and the saved actions; draw the box on the first and last frame."""
    z = np.load(f)
    S, A = z["states"], z["actions"]  # [T + 1, S], [T, A]
    env.regenerate_obs_from_state(S[0])
    diff = [float(np.abs(env.get_sim_state() - S[0]).max())]
    for a in A:
        env.step(a)
        diff.append(float(np.abs(env.get_sim_state() - S[len(diff)]).max()))
    names = goal_objects(env)
    rc = project(env, points(env, S[-1], names))
    r0, c0, side = square(rc)
    for t in (0, len(S) - 1):
        im = Image.fromarray(big(env, S[t]))
        d = ImageDraw.Draw(im)
        d.rectangle((c0, r0, c0 + side, r0 + side), outline=(255, 0, 255), width=3)
        for r, c in rc:
            d.ellipse((c - 5, r - 5, c + 5, r + 5), outline=(0, 255, 255), width=2)
        im.save(out / f"check_{f.parent.parent.name}_{f.stem}_t{t}.png")
    print(f"CHECK {f.parent.parent.name}/{f.name}: T={len(A)} replay max state diff {max(diff):.3g} "
          f"(first step over 1e-6: {next((t for t, x in enumerate(diff) if x > 1e-6), None)}) goal {names} "
          f"box {(r0, c0, side)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--steps", required=True, help="coarse, or a JSON file {rollout: [steps]}")
    ap.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--runs", type=Path, nargs="*", default=[])
    ap.add_argument("--tails", type=Path, nargs="*", default=[])
    a = ap.parse_args()
    if not a.runs + a.tails:
        ap.error("give --runs, --tails or both")
    a.out.mkdir(parents=True, exist_ok=True)
    chosen = None if a.steps == "coarse" else json.loads(Path(a.steps).read_text())
    tails = {r.resolve() for r in a.tails}
    files = sorted(f for r in [*a.runs, *a.tails] for f in (r / "rollouts").glob("seed*_*_*.npz")
                   if int(NAME.fullmatch(f.name)[3]) in TEST_STATES)
    files = files[a.shard[0]::a.shard[1]]
    by_task = {}
    for f in files:
        by_task.setdefault(int(NAME.fullmatch(f.name)[2]), []).append(f)
    tasks = e7.original_tasks()
    for task_id, fs in sorted(by_task.items()):
        task, _ = tasks[task_id]
        env = create_libero_environment(task, e7.PROTOCOL["camera_resolution"], _episode_seed(0, task_id, 0))
        env.reset()  # robosuite shows gripper and site markers until the first reset
        env.env.visualize(vis_settings={v: False for v in env.env._visualizations})
        if a.check:
            check(env, fs[0], a.out)
            env.close()
            continue
        names = ["(" + " ".join(s) + ")" for s in env.env.parsed_problem["goal_state"]]
        objs = goal_objects(env)
        for f in fs:
            run = f.parent.parent
            dst = a.out / f"{run.name}_{f.name}"
            if dst.exists():
                raise FileExistsError(f"{dst} is from an earlier run")
            if chosen is not None and dst.stem not in chosen:
                continue
            tail = run.resolve() in tails
            seed, _, state = map(int, NAME.fullmatch(f.name).groups())
            S = np.load(f)["states"]  # [T + 1, S]
            P = np.stack([preds(env, s) for s in S])  # [T + 1, P]
            done = P.all(1)
            if not (done.any() if tail else done[-1]) or done[0]:
                continue
            first = int(np.flatnonzero(done)[0])
            st = np.unique(np.r_[coarse(len(S) - 1), first - 1, first] if chosen is None else chosen[dst.stem])
            box = square(project(env, points(env, S[-1], objs)))
            full = np.array([render(env, S[t], a.size) for t in st], dtype=object)  # [N]
            crp = np.array([crop(env, S[t], box, a.size) for t in st] if chosen else [], dtype=object)  # [N] or none
            np.savez(dst, steps=st, full=full, crop=crp, box=np.array(box), pred_all=P, predicates=np.array(names), task=task_id,
                     state=state, seed=seed, run=run.name, policy=policy(run), tail=tail)
            print(f"{dst.name}: T={len(S) - 1} first success {first} frames={len(st)} tail={tail} box={box}",
                  flush=True)
        env.close()


if __name__ == "__main__":
    main()
