"""Optional LIBERO replay. Reads the source demonstration HDF5 files in place.

Run from the repository root in its ordinary LIBERO environment with scripts
on PYTHONPATH. The routine overwrites fixture transforms only inside a fresh
diagnostic simulator which is never used for policy evaluation.
"""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace


def check(value, why):
    if not value:
        raise ValueError(why)


def snapshot(env):
    """Keep fixture transforms separately from the dynamic state vector."""
    import numpy as np

    model = env.sim.model
    transforms = {}
    for name, fixture in env.env.fixtures_dict.items():
        k = model.body_name2id(fixture.root_body)
        transforms[name] = (np.array(model.body_pos[k]), np.array(model.body_quat[k]))
    return transforms


def substitute(env, source):
    model = env.sim.model
    check(source.keys() == env.env.fixtures_dict.keys(), "Different fixture names")
    for name, (position, quaternion) in source.items():
        k = model.body_name2id(env.env.fixtures_dict[name].root_body)
        model.body_pos[k] = position
        model.body_quat[k] = quaternion
    env.sim.forward()


def evaluate(env, task, trajectories):
    import numpy as np
    from corr2.vlm import units

    goals = env.env.parsed_problem["goal_state"]
    predicates = ["(" + " ".join(g) + ")" for g in goals]
    units_ = units(SimpleNamespace(task=task, meta={"predicates": predicates}))

    def bits(state):
        env.set_state(state)
        env.sim.forward()
        truth = [bool(env.env._eval_predicate(g)) for g in goals]
        return [all(truth[i] for i in indices) for _, indices in units_]

    outputs = []
    for path in trajectories:
        answers = np.array([bits(row) for row in path], dtype="uint8")
        check(np.max(abs(path[-1]-env.get_sim_state())) < 1e-8, "Restored state mismatch")
        check(bool(answers[-1].all()) == bool(env.check_success()), "Goal definition mismatch")
        outputs.append(answers)
    return outputs


def crossover(suite, task, trajectories):
    from wam_interp.evaluations.LIBERO.environment import create_libero_environment

    view = suite.get_task(task)
    one = create_libero_environment(view, 128, 20261215 + task)
    try:
        one.reset()
        poses = snapshot(one)
        a = evaluate(one, task, trajectories)
    finally:
        one.close()

    two = create_libero_environment(view, 128, 20261217 + task)
    try:
        two.reset()
        original = snapshot(two)
        b = evaluate(two, task, trajectories)
        substitute(two, poses)
        c = evaluate(two, task, trajectories)
        substitute(two, original)
        d = evaluate(two, task, trajectories)
    finally:
        two.close()
    return a, b, c, d


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--demos", type=Path, required=True, help="Folder containing the ten *_demo.hdf5 files")
    cli.add_argument("--task", type=int, choices=range(10), help="Omit to check all tasks")
    cli.add_argument("--reference", type=Path, default=Path(__file__).resolve().parent / "numbers/fixtures.json")
    args = cli.parse_args()

    import h5py
    import numpy as np
    from corr2.vlm import TASKS
    from wam_interp.evaluations.LIBERO.runner import _get_suite

    summary = json.loads(args.reference.read_bytes())
    suite = _get_suite("libero_10")
    for task in range(10) if args.task is None else [args.task]:
        check(suite.get_task(task).name == TASKS[task], "Expected ordinary LIBERO-10 order")
        with h5py.File(args.demos / (TASKS[task] + "_demo.hdf5"), "r") as f:
            trajectories = [f[f"data/demo_{i}/states"][:] for i in range(38, 50)]
        digest = sha256(b"".join(sha256(path.tobytes()).digest() for path in trajectories)).hexdigest()
        check(digest == summary["state_banks"][task], "Source trajectory digest")
        ref = summary["cross"]["by_task"][task]
        a, b, c, d = crossover(suite, task, trajectories)
        result = np.stack([np.concatenate(q) for q in (a, b, c, d)])
        check(sha256(result.tobytes()).hexdigest() == summary["predicate_banks"][task],
              "Rerun differs from reference. Check the simulator, seed and fixtures.")
        check(result[0].size == ref["tests"], "Question count")
        check(np.array_equal(result[0], result[2]), "Substitution did not recover the original answers")
        check(np.array_equal(result[1], result[3]), "Reverting poses did not recover the second answers")
        different = sum(not np.array_equal(first, second) for first, second in zip(a, b))
        bits = int(np.count_nonzero(result[0] != result[1]))
        check((different, bits) == (ref["changed_histories"], ref["changed_bits"]), "Incorrect counts")
        print(f"Task {task}   differences on {different}/12 trajectories, {bits}/{result[0].size} answers",
              flush=True)


if __name__ == "__main__":
    main()
