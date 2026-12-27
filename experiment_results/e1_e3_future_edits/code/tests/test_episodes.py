"""Our episode loop against the repository's run_libero_episode, on the real simulator and tiny random models: the
same commands and the same path, step by step. Needs LIBERO-Plus and its assets."""
import importlib.metadata as metadata

import numpy as np
import pytest

import tiny
from e1e3.common import protocol
from e1e3.episodes import SETTINGS, episode_seed, play
from e1e3.scenes import FORMATS, tasks_of

NEW = int(metadata.version("transformers").split(".")[0]) >= 5


@pytest.mark.parametrize("model", ["openwam"] if NEW else ["fastwam", "lingbot_va"])
def test_same_as_repository(model):
    from wam_interp.evaluations._libero_rollout import run_libero_episode
    from wam_interp.evaluations.LIBERO.config import LiberoEvalConfig
    from wam_interp.evaluations.LIBERO.environment import (create_libero_environment, reset_to_initial_state,
                                                           step_libero)

    task_id, trial, limit = 0, 1, 34
    task, states = tasks_of(protocol())[task_id]
    policy, rules = tiny.build(model), SETTINGS[model]
    summary, ours = play(policy, task, states[trial], task_id, trial, max_steps=limit)

    seen, commands = [], []

    def step(env, action, **kwargs):
        result = step_libero(env, action, **kwargs)
        seen.append(result.observation.state["eef_position"].copy())
        commands.append(np.array(action, np.float64))
        return result

    class PerCallSeed:  # OpenWAM's adapter fixes seed 42; every call gets its episode's seed here, as in E7
        def __init__(self, adapter):
            self.adapter = adapter

        def __getattr__(self, name):
            return getattr(self.adapter, name)

        def inference_defaults(self):
            return {k: v for k, v in self.adapter.inference_defaults().items() if k != "seed"}

    env = create_libero_environment(task, FORMATS[policy.form][0], episode_seed(42, task_id, 0))
    config = LiberoEvalConfig(task_suite_name="libero_10", seed=42, action_horizon=rules["horizon"],
                              replan_steps=rules["replan"], num_steps_wait=rules["wait"], max_steps=limit,
                              camera_resolution=FORMATS[policy.form][0], inference_options=rules["options"])
    try:
        result = run_libero_episode(model=PerCallSeed(policy.adapter), env=env, task=task, task_id=task_id,
                                    trial_index=trial, initial_state_index=trial, initial_state=states[trial],
                                    config=config, seed=episode_seed(42, task_id, trial), max_steps=limit,
                                    reset_fn=reset_to_initial_state, step_fn=step, environment="libero")
    finally:
        env.close()
    wait = rules["wait"]
    assert result.policy_steps == summary["steps"] == limit and result.inference_calls == summary["calls"]
    assert np.array_equal(np.array(commands[wait:]), ours["commands"])
    assert np.array_equal(np.array(seen[wait - 1:]), ours["eef"])
