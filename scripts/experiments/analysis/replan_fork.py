"""Replan study, stage 2: sim fork of a recorded closed-loop run (simulator only, no model).

    python replan_fork.py <run dir (recorded, --record)> <out dir> [task dir names ...]

Replays every recorded episode exactly as the runner did: one env per task (same env seed), episodes in trial
order, episode seed, init state, no-op warm-up, then the recorded executed commands. At every replan it
snapshots the simulator, runs that replan's whole 32-step chunk open loop, restores, and continues.
Out: <out>/<task dir>/ep{k:03d}.npz with ``full`` [R, 33, 3] (EEF at chunk steps 0..32) and ``t``, plus
<out>/checks.json. Checks: replayed EEF == recording at every step; the branch's first executed steps ==
recording; the first branch run twice is identical. Any mismatch above 1 mm stops the job (pre-registered).
"""
import json
import sys
from pathlib import Path

import numpy as np

from wam_interp.evaluations._libero_rollout import LIBERO_DUMMY_ACTION, _episode_seed, _seed_environment
from wam_interp.evaluations.LIBERO.environment import (create_libero_environment, initial_states_for_task,
                                                        reset_to_initial_state, restore_state, snapshot_state,
                                                        step_libero)
from wam_interp.evaluations.LIBERO.runner import _get_suite

TOL_M = 1e-3


def replay(env, task, trial, init, z, cfg):
    instr, meta = str(task.language), {"task_id": trial["task_id"], "trial_index": trial["trial_index"]}
    eef = lambda o: np.asarray(o.state["eef_position"], np.float64)  # noqa: E731
    step = lambda a: step_libero(env, a, instruction=instr, metadata=meta).observation  # noqa: E731

    def branch(obs, chunk):
        return np.array([eef(obs)] + [eef(step(a)) for a in chunk])  # [33, 3]

    _seed_environment(env, trial["seed"])
    obs = reset_to_initial_state(env, init, instruction=instr, metadata=meta)
    for _ in range(cfg["num_steps_wait"]):
        obs = step(LIBERO_DUMMY_ACTION)
    rec = z["eef"].astype(np.float64)
    n_steps = len(rec) - 1
    if n_steps != trial["policy_steps"] or trial["warmup_steps"] != cfg["num_steps_wait"]:
        raise ValueError(f"recording does not match the result JSON: {n_steps} vs {trial}")
    dev, pre, full, done, det = [float(np.abs(eef(obs) - rec[0]).max())], [], [], 0, None
    for i, t in enumerate(z["t"]):
        if t != done:
            raise ValueError(f"replan {i} at step {t}, replay is at {done}")
        snap = snapshot_state(env)
        path = branch(obs, z["cmd"][i])
        if i == 0:
            restore_state(env, snap)
            det = float(np.abs(branch(obs, z["cmd"][i]) - path).max())
        n = min(cfg["replan_steps"], n_steps - done)
        pre.append(float(np.abs(path[1:n + 1] - rec[done + 1:done + n + 1]).max()))
        full.append(path)
        restore_state(env, snap)
        for a in z["cmd"][i][:n]:
            obs = step(a)
            done += 1
            dev.append(float(np.abs(eef(obs) - rec[done]).max()))
    if done != n_steps:
        raise ValueError(f"replayed {done} of {n_steps} steps")
    return np.stack(full), {"steps": n_steps, "replans": len(full), "replay_dev_m": max(dev),
                            "branch_prefix_dev_m": max(pre), "branch_repeat_dev_m": det}


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    checks = {}
    for cdir in sorted(run.glob("closed_loop/*/denoise_0")):
        name = cdir.parent.name
        if only and name not in only:
            continue
        (res_path,) = cdir.glob("libero_*.json")
        J = json.loads(res_path.read_text())
        cfg, (tres,) = J["config"], J["tasks"]
        task_id = int(tres["task_id"])
        suite = _get_suite(cfg["task_suite_name"])
        task, inits = suite.get_task(task_id), initial_states_for_task(suite, task_id)
        trials = tres["trials"]
        npz = sorted((cdir / "traj").glob("ep*.npz"))
        if len(npz) != len(trials):
            raise ValueError(f"{name}: {len(npz)} recordings for {len(trials)} trials")
        env = create_libero_environment(task, cfg["camera_resolution"], _episode_seed(cfg["seed"], task_id, 0))
        (out / name).mkdir(parents=True, exist_ok=True)
        try:
            for k, trial in enumerate(trials):
                with np.load(cdir / "traj" / f"ep{k:03d}.npz") as f:
                    z = {key: f[key] for key in ("eef", "t", "cmd")}
                full, chk = replay(env, task, trial, inits[trial["initial_state_index"]], z, cfg)
                np.savez(out / name / f"ep{k:03d}.npz", full=full, t=z["t"])
                checks[f"{name}/ep{k:03d}"] = chk
                print(name, k, json.dumps(chk), flush=True)
                worst = max(chk["replay_dev_m"], chk["branch_prefix_dev_m"], chk["branch_repeat_dev_m"])
                if worst > TOL_M:
                    (out / "checks.json").write_text(json.dumps(checks, indent=1))
                    raise SystemExit(f"KILL: replay mismatch {worst:.2e} m > 1 mm at {name}/ep{k:03d}")
        finally:
            env.close()
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    devs = np.array([[c["replay_dev_m"], c["branch_prefix_dev_m"], c["branch_repeat_dev_m"]] for c in checks.values()])
    print("episodes", len(checks), "max replay / prefix / repeat dev (m):", devs.max(0).tolist(), flush=True)


if __name__ == "__main__":
    main()
