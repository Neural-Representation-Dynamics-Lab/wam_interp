"""One call on one ID start state, no episode: the record and inject wrappers leave the normal chunk alone.

record: the returned actions equal the plain IDM actions bitwise, and the stored change is first_frame minus IDM
on the executed steps. inject: the returned actions are the plain ones plus the drawn change on the executed
steps, and equal to them after. Run from wt_e7_fwmask with the e7_env.sh environment:
check_smoke.py <out.json> <checkpoint> <dataset stats>
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, "scripts")
import e7_fastwam_action_change as change  # noqa: E402
import e7_fastwam_normal as normal  # noqa: E402
import e7_future_ablation as e7  # noqa: E402
from wam_interp.evaluations._libero_rollout import _request_for_call  # noqa: E402
from wam_interp.evaluations.LIBERO import LiberoEvalConfig  # noqa: E402
from wam_interp.evaluations.LIBERO.environment import (  # noqa: E402
    LIBERO_DUMMY_ACTION, create_libero_environment, reset_to_initial_state, step_libero,
)

adapter = normal.load_adapter(Path(sys.argv[2]), Path(sys.argv[3]))
config = LiberoEvalConfig(task_suite_name="libero_10", inference_options={"condition": "idm"}, **e7.PROTOCOL)
task, states = e7.original_tasks()[0]
env = create_libero_environment(task, e7.PROTOCOL["camera_resolution"], seed=0)
obs = reset_to_initial_state(env, states[0], instruction=task.language, metadata={})
for _ in range(e7.PROTOCOL["num_steps_wait"]):
    obs = step_libero(env, LIBERO_DUMMY_ACTION, instruction=task.language, metadata={}).observation
env.close()
request = _request_for_call(config, adapter, adapter.prepare_observation(obs), episode_seed=7, inference_call=0)

plain = adapter.predict_action(request).actions
first_frame = adapter.predict_action(replace(request, condition="first_frame")).actions
recorded = change.ChangeRecorder(adapter).predict_action(request)
stored = torch.tensor(recorded.metadata["first_frame_change"])
expected = first_frame[:change.STEPS].float() - plain[:change.STEPS].float()

bank = [(True, torch.stack([stored, 2 * stored])), (False, torch.stack([3 * stored]))]
checks = {"record_actions_bitwise": bool(torch.equal(recorded.actions, plain)),
          "record_change_shape": list(stored.shape),
          "record_change_is_first_frame_minus_idm": bool(torch.equal(stored, torch.tensor(expected.tolist()))),
          "record_change_mean_abs": float(stored.abs().mean())}
for sequence in (False, True):
    policy = change.ChangeInjection(adapter, bank, sequence=sequence)
    policy.begin_episode(None)
    result = policy.predict_action(request)
    draw = result.metadata["injected_change"]
    used = bank[0][1][draw["bank_call"]] if sequence else policy.flat[draw["bank_index"]]
    name = "sequence" if sequence else "independent"
    checks[name] = {"draw": draw,
                    "executed_steps_are_plain_plus_change": bool(torch.equal(
                        result.actions[:change.STEPS], plain[:change.STEPS] + used.to(plain))),
                    "later_steps_bitwise": bool(torch.equal(result.actions[change.STEPS:], plain[change.STEPS:])),
                    "plain_left_alone": bool(torch.equal(adapter.predict_action(request).actions, plain))}
Path(sys.argv[1]).write_text(json.dumps(checks, indent=1))
print(json.dumps(checks))
flags = [v for k, v in checks.items() if isinstance(v, bool)] + [v for c in ("independent", "sequence")
                                                               for k, v in checks[c].items() if isinstance(v, bool)]
print("SMOKE", "PASS" if all(flags) and checks["record_change_shape"] == [change.STEPS, 7] else "FAIL", flush=True)
