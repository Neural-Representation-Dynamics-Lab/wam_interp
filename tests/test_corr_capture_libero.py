"""CORR2 capture on the real LIBERO-10 simulator with a scripted policy and no model (the cluster job's preflight)."""

import json
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("libero")
pytest.importorskip("robosuite")

from test_corr_capture import NPZ, FakeAdapter, FakeImagery, script  # noqa: E402
from wam_interp.experiments import corr_capture as cc  # noqa: E402
from wam_interp.types import InferenceResult  # noqa: E402

RES = script.PROTOCOL["lingbot_va"]["camera_resolution"]


class Scripted(FakeAdapter):
    """Sweeps the gripper along x, then y, then z, opening and closing it; ignores seeds, so branches repeat main."""

    def __init__(self):
        super().__init__({})
        self.steps = 0

    def begin_episode(self, observation):
        super().begin_episode(observation)
        self.steps = 0

    def observe_step(self, observation, action):
        super().observe_step(observation, action)
        self.steps += 1

    def predict_action(self, request, action_seed=None):
        phase = self.steps // 16 % 3
        actions = np.zeros((16, 7))
        actions[:, phase] = 0.15
        actions[:, 6] = 1.0 if phase == 1 else -1.0
        self.last, self._frames = (request.seed, action_seed), []
        return InferenceResult(actions=actions)


def capture(task_id, task, state, branch, tmp_path, name):
    config = replace(script.LiberoEvalConfig(task_suite_name=script.SUITE, seed=42, **script.PROTOCOL["lingbot_va"]),
                     max_steps=60)
    adapter = Scripted()
    cap, result, _, envs = script.episode(adapter, FakeImagery(adapter, {}, RES), task, task_id, 0, state, 42,
                                          branch, config)
    meta = {"model": "scripted", "suite": script.SUITE, "task_id": task_id, "bddl_file": task.bddl_file,
            "instruction": task.language, "init_id": 0, "seed": 42, "replan_steps": 16, "action_horizon": 16,
            "success": bool(result.success), "n_steps": len(cap.rows), "category": "id"}
    stem = tmp_path / name / "libero_10_t00_i00_s42"
    cap.write(stem, meta)
    return cap, envs, stem


@pytest.mark.parametrize("task_id", [0, 2, 9])
def test_real_env_capture(tmp_path, task_id):
    suite = script._get_suite(script.SUITE)
    check_capture(task_id, suite.get_task(task_id), script.initial_states_for_task(suite, task_id)[0], tmp_path)


def check_capture(task_id, task, state, tmp_path):
    """A scripted 60-step capture with and without branches on the real simulator: files, branching and V5."""
    plain, envs, _ = capture(task_id, task, state, (0, [], []), tmp_path, "plain")
    for e in envs:
        e.close()
    cap, envs, stem = capture(task_id, task, state, (1, [0], [1]), tmp_path, "branched")
    env = envs[0]
    side = json.loads(stem.with_suffix(".json").read_text())
    with np.load(stem.with_suffix(".npz"), allow_pickle=True) as z:
        z = {k: z[k] for k in z.files}
    goal = env.env.parsed_problem["goal_state"]
    assert side["objects"] == list(env.obj_of_interest) and len(side["predicates"]) == len(goal) >= 2
    assert z["pred"].shape == (side["n_steps"], len(goal)) and set(NPZ) == set(z)
    assert np.ptp(z["eef_pos"], axis=0).max() > 0.05 and np.ptp(z["gripper_qpos"], axis=0).max() > 0.005

    # Branching (here with the main's own commands) leaves the main rollout bit-identical, even its renders.
    assert script.main_differs(plain, cap) == []
    # A branch restored from sim_state[t0] that repeats the main's commands follows the main trajectory.
    gaps = []
    for b, c in enumerate(z["br_c"]):
        t0 = z["t0"][c]
        n = min(16, len(z["eef_pos"]) - 1 - t0)
        gaps.append(np.abs(z["br_eef_pos"][b, :n + 1] - z["eef_pos"][t0:t0 + n + 1]).max())
    print(f"task {task_id}: branch replay max EEF gap {max(gaps):.2e} m")
    assert max(gaps) < 1e-4  # exact: the branch runs in the main env from snapshot_state

    # V5: the projected EEF lands on the gripper in the saved frame; the other flip convention does not.
    proj = cc.projection(env, cap, list(range(0, len(cap.rows), 4)))["summary"]
    print(f"task {task_id}: projection {proj}")
    assert proj["pass"] and proj["gripper_visible"] >= proj["checked"] - 2
    assert proj["other_flip_in_box_frac"] < 1.0
    # sim_state re-renders the frame; the EEF differs by ~1.5e-4 m because a stepped env reports site positions from
    # before its last substep while regenerate_obs_from_state recomputes them (smoke 25251)
    assert proj["max_rerender_mae"] < 1.0 and proj["max_eef_err_m"] < 1e-3
    for e in envs:
        e.close()
