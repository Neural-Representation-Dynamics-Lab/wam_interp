"""Normal episodes of each policy, with its own LIBERO settings: is it as good here as it is known to be?

    python -m e1e3.episodes --model fastwam
    python -m e1e3.episodes --model lingbot_va --set rest     (the full run: the episodes the smoke test left out)
"""
import argparse
import os
import time

from .closedloop import SETTINGS, episode, episode_seed
from .common import WORK, protocol, work_through, write_json, write_npz
from .models import load
from .scenes import parse, tasks_of
from .sim import Scene


def play(policy, task, initial_state, task_id, trial, *, base_seed=42, max_steps=None):
    """One normal episode, set up as the repository's runner does -> (summary, arrays)."""
    began = time.perf_counter()
    seed = episode_seed(base_seed, task_id, trial)
    scene = Scene(task, initial_state, warmup=SETTINGS[policy.name]["wait"],
                  seed=episode_seed(base_seed, task_id, 0), episode_seed=seed)
    try:
        summary, arrays = episode(policy, scene, scene.warm, seed, limit=max_steps)
        return {"task": task_id, "trial": trial, **summary, "seconds": time.perf_counter() - began}, arrays
    finally:
        scene.close()


def baseline(model, which="smoke"):
    """(task, state) pairs: the smoke test's normal episodes, spread over the tasks, or the rest of all 50."""
    count = protocol()["gates"][f"{model}_episodes"]
    every = [(task, state) for state in range(5) for task in range(10)]
    if os.environ.get("E1E3_TINY"):
        every = every[:2 * count]
    return every[:count] if which == "smoke" else every[count:]


def run_all(policy, tasks, names, max_steps=None):
    """Play the normal episodes that are missing -> the names that failed."""
    folder = WORK / "results" / "baseline" / policy.name
    max_steps = max_steps or (30 if os.environ.get("E1E3_TINY") else None)

    def run(name, _):
        task_id, state = parse(name)
        summary, arrays = play(policy, tasks[task_id][0], tasks[task_id][1][state], task_id, state,
                               max_steps=max_steps)
        write_npz(folder / f"{name}.npz", arrays)
        write_json(folder / f"{name}.json", {**summary, "model": policy.name})
        print(f"{policy.name} {name}: {'solved' if summary['success'] else 'not solved'} in {summary['steps']} steps, "
              f"{summary['seconds']:.0f} s ({summary['model_seconds']:.0f} s model)", flush=True)

    return work_through([(n, n) for n in names], lambda n: folder / f"{n}.json", run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=tuple(SETTINGS))
    parser.add_argument("--set", choices=("smoke", "rest"), default="smoke")
    parser.add_argument("--max-steps", type=int, help="shorter episodes, for rehearsals",
                        default=30 if os.environ.get("E1E3_TINY") else None)
    parser.add_argument("--only", nargs="+", help="only these starts, e.g. t0_s0")
    args = parser.parse_args()
    proto, folder = protocol(), WORK / "results" / "baseline" / args.model
    names = args.only or [f"t{t}_s{s}" for t, s in baseline(args.model, args.set)]
    if all((folder / f"{n}.json").exists() for n in names):
        print("nothing left to do")
        return
    failed = run_all(load(args.model, WORK / "weights"), tasks_of(proto), names, args.max_steps)
    if failed:
        raise SystemExit(f"{len(failed)} episodes failed: {failed}")


if __name__ == "__main__":
    main()
