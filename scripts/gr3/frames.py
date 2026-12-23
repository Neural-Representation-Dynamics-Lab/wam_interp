"""Goal reader v3 data: re-render saved closed-loop rollouts with simulator goal labels at every rendered frame.

Each rollout file (<run>/rollouts/seed<S>_<task>_<state>.npz, `states` [T + 1, S]) is restored step by step in the
live libero_10 env of its task. Goal conjuncts are evaluated at every step; frames are rendered only at the steps
`pick.steps` picks (dense around each conjunct change, sparse elsewhere, and the last two steps). Writes one npz per
rollout to --out: jpg [N] (upright agentview JPEG bytes, quality 92), steps [N], pred bool [N, P], pred_all bool
[T + 1, P], predicates [P], task, state, seed, run, policy.
GR4a (training data for the reader): --states keeps only those starts; --crop also stores crop [N], the goal-object crop
of each frame (gr3/dense.py: box from the goal objects at the last step); --tail-every K also renders every K-th step
from the first success to the end (rollouts run on past success, cl_timing.py --tail).

    python scripts/gr3/frames.py --out OUT --size 224 [--states 0 1 2] [--crop] [--tail-every K] RUN_DIR...
"""
import argparse
import io
import re
from pathlib import Path

import numpy as np
from PIL import Image

import e7_future_ablation as e7
from gr3 import pick
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment

NAME = re.compile(r"seed(\d+)_(\d+)_(\d+)\.npz")


def policy(run):
    return "lingbot_va" if run.parent.name == "cllb" else "fastwam_idm"


def preds(env, state):
    e = env.env
    e.sim.set_state_from_flattened(state)
    e.sim.forward()
    return np.array([bool(e._eval_predicate(s)) for s in e.parsed_problem["goal_state"]])  # [P]


def render(env, state, size):
    raw = env.regenerate_obs_from_state(state)["agentview_image"][::-1]  # OpenGL rows flipped -> upright
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(raw)).resize((size, size), Image.Resampling.BICUBIC).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--states", type=int, nargs="+")
    ap.add_argument("--crop", action="store_true")
    ap.add_argument("--tail-every", type=int)
    ap.add_argument("runs", type=Path, nargs="+")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from gr3 import dense  # dense imports this module
    files = sorted(f for r in a.runs for f in (r / "rollouts").glob("seed*_*_*.npz")
                   if a.states is None or int(NAME.fullmatch(f.name)[3]) in a.states)
    by_task = {}
    for f in files:
        by_task.setdefault(int(NAME.fullmatch(f.name)[2]), []).append(f)
    tasks = e7.original_tasks()
    for task_id, fs in sorted(by_task.items()):
        task, _ = tasks[task_id]
        env = create_libero_environment(task, e7.PROTOCOL["camera_resolution"], _episode_seed(0, task_id, 0))
        env.reset()  # robosuite shows gripper and site markers until the first reset
        env.env.visualize(vis_settings={v: False for v in env.env._visualizations})
        names = ["(" + " ".join(s) + ")" for s in env.env.parsed_problem["goal_state"]]
        objs = dense.goal_objects(env)
        for f in fs:
            dst = a.out / f"{f.parent.parent.name}_{f.name}"
            if dst.exists():
                continue
            seed, _, state = map(int, NAME.fullmatch(f.name).groups())
            S = np.load(f)["states"]  # [T + 1, S]
            P = np.stack([preds(env, s) for s in S])  # [T + 1, P]
            st = pick.steps(P) if a.tail_every is None else pick.tail(P, pick.steps(P), a.tail_every)
            jpg = np.array([render(env, S[t], a.size) for t in st], dtype=object)  # [N]
            again = np.stack([preds(env, S[t]) for t in st])
            if not np.array_equal(again, P[st]):
                raise RuntimeError(f"{f}: predicates differ between the two evaluations")
            extra = {}
            if a.crop:
                box = dense.square(dense.project(env, dense.points(env, S[-1], objs)))
                extra = {"crop": np.array([dense.crop(env, S[t], box, a.size) for t in st], dtype=object), "box": np.array(box)}
            np.savez(dst, **extra, jpg=jpg, steps=st, pred=P[st], pred_all=P, predicates=np.array(names),
                                task=task_id, state=state, seed=seed, run=f.parent.parent.name,
                                policy=policy(f.parent.parent))
            print(f"{dst.name}: T={len(S) - 1} frames={len(st)} success={bool(P[-1].all())}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
