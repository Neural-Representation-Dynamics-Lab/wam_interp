"""Our simulator code against the script E7 used (scripts/e1_simulator_pairs.run_reference), on real starts: the same
path, commands, object positions and camera images, bit for bit, at both camera sizes. Needs LIBERO-Plus and its
assets."""
import sys
from contextlib import contextmanager

import numpy as np
import pytest

from e1e3.common import REPO, protocol
from e1e3.scenes import hover, tasks_of
from e1e3.sim import CAMERAS, NOOP, Scene

sys.path.insert(0, str(REPO / "scripts"))


class Plain:
    """Stands in for run_reference's colour capture, which is not used here (as in e7_scripted_future.py)."""
    enabled, latest, geom_ids, material_id, convention = False, {}, np.zeros(0, dtype=int), -1, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@contextmanager
def only(task, states):
    from types import SimpleNamespace
    from wam_interp.evaluations.LIBERO import environment, runner

    saved = runner._get_suite, environment.initial_states_for_task
    runner._get_suite = lambda name: SimpleNamespace(get_task=lambda task_id: task)
    environment.initial_states_for_task = lambda suite, task_id: states
    try:
        yield
    finally:
        runner._get_suite, environment.initial_states_for_task = saved


def reference(proto, task_id, state, label, size):
    from e1_simulator_pairs import run_reference

    task, states = tasks_of(proto)[task_id]
    config = {**proto["reach"], "suite": "libero_10", "environment_seed": 0, "camera_resolution": size,
              "warmup_steps": proto["warmup_steps"], "frame_steps": [], "task_id": task_id,
              "targets": proto["pairs"][str(task_id)]}
    with only(task, states):
        arrays, _ = run_reference(config, state, label, capture=False, capture_factory=lambda env: Plain())
    return arrays


@pytest.mark.parametrize("task_id, state", [(4, 0)])
def test_same_as_e7(task_id, state):
    proto = protocol()
    label, name = list(proto["pairs"][str(task_id)].items())[0]
    task, states = tasks_of(proto)[task_id]
    scene = Scene(task, states[state], warmup=proto["warmup_steps"])
    try:
        scene.load(scene.warm.after)
        goal = hover(scene, proto, name)
        for size in (256, 128):
            want = reference(proto, task_id, state, label, size)
            run = scene.reach(scene.warm, goal, proto["reach"]["controller"], {"clip": ({}, size)}, range(33))
            assert np.array_equal(run["eef"], want["eef_position"])
            assert np.array_equal(run["commands"], want["commands"])
            assert np.array_equal(run["objects"], want["object_position"])
            for camera in CAMERAS:
                assert np.array_equal(run["frames"]["clip"][camera], want[camera])
            shot, state_now = scene.observe(scene.warm, {"now": ({}, size)})
            for camera in CAMERAS:
                assert np.array_equal(shot["now"][camera], want[camera][0])
            for key, value in state_now.items():
                assert np.array_equal(value, want[key][0])
        # Edits leave no trace: after a tint, dimmed lights and a moved object, the start looks as before.
        before = scene.observe(scene.warm, {"now": ({}, 256)})[0]["now"]
        with scene.look(tint=(proto["surfaces"]["table"], 0.5), light=0.5):
            tinted = scene.images(256)
        scene.load(scene.warm.after)
        scene.place(name, (0.03, 0.0))
        scene.step(NOOP)
        after = scene.observe(scene.warm, {"now": ({}, 256)})[0]["now"]
        assert all(np.array_equal(before[c], after[c]) for c in CAMERAS)
        assert not np.array_equal(before["agentview"], tinted["agentview"])
    finally:
        scene.close()
