"""Open-loop checks of the Fast-WAM masks on the first state of five ID tasks. No episode is run.

1. With the ablation attached and condition normal, idm gives the unpatched actions bitwise.
2. Every mask leaves the video K/V cache as it was.
3. first_frame against idm with both future frames masked: the first frame's K/V, and the actions when
   first_frame is handed the action noise idm drew (the two paths draw it at different points of the stream).
4. How far each full mask moves the executed steps from normal idm.

Run from wt_e7_fwmask with the e7_env.sh environment: check_open_loop.py <out.json> <checkpoint> <dataset stats>
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, "scripts")
import e7_fastwam_normal as fastwam  # noqa: E402
import e7_future_ablation as e7  # noqa: E402
from wam_interp.evaluations._libero_rollout import _request_for_call  # noqa: E402
from wam_interp.evaluations.LIBERO import LiberoEvalConfig  # noqa: E402
from wam_interp.evaluations.LIBERO.environment import (  # noqa: E402
    LIBERO_DUMMY_ACTION, create_libero_environment, reset_to_initial_state, step_libero,
)
from wam_interp.interventions.future_conditioning import FULL_MASKS, FastWAMFutureAblation  # noqa: E402

OUT = Path(sys.argv[1])
EXECUTED = e7.PROTOCOL["replan_steps"]


class Noise:
    """Stands in for torch.randn: keeps what it draws, or hands back ``give`` where the shape matches."""

    def __init__(self):
        self.randn, self.drawn, self.give = torch.randn, [], None

    def __call__(self, *args, **kwargs):
        out = self.randn(*args, **kwargs)
        if self.give is not None and out.shape == self.give.shape:
            return self.give.to(out)
        self.drawn.append(out)
        return out


class Cache:
    """Keeps the video K/V the last prefill returned."""

    def __init__(self, mot):
        self.prefill, self.last = mot.prefill_video_cache_tensor, None
        mot.prefill_video_cache_tensor = self

    def __call__(self, **kwargs):
        self.last = self.prefill(**kwargs)
        return self.last


def same(a, b):
    return all(torch.equal(x, y) for pair in zip(a, b) for x, y in zip(*pair))


adapter = fastwam.load_adapter(Path(sys.argv[2]), Path(sys.argv[3]))
model = adapter.model
config = LiberoEvalConfig(task_suite_name="libero_10", inference_options={"condition": "idm"}, **e7.PROTOCOL)
tasks = e7.original_tasks()
noise = Noise()
torch.randn = noise

requests = {}
for task_id in range(0, 10, 2):
    task, states = tasks[task_id]
    env = create_libero_environment(task, e7.PROTOCOL["camera_resolution"], seed=0)
    obs = reset_to_initial_state(env, states[0], instruction=task.language, metadata={})
    for _ in range(e7.PROTOCOL["num_steps_wait"]):
        obs = step_libero(env, LIBERO_DUMMY_ACTION, instruction=task.language, metadata={}).observation
    env.close()
    requests[task_id] = _request_for_call(config, adapter, adapter.prepare_observation(obs), episode_seed=7,
                                          inference_call=0)

unpatched = {task_id: adapter.predict_action(request).actions for task_id, request in requests.items()}
cache = Cache(model.mot)
ablation = FastWAMFutureAblation(model)

rows = []
for task_id, request in requests.items():
    ablation.condition = "normal"
    noise.drawn = []
    normal = adapter.predict_action(request).actions
    normal_cache = cache.last
    action_noise = noise.drawn[-1]
    frame = normal_cache[0][0].shape[1] // 3
    row = {"task_id": task_id, "tokens_per_frame": frame, "normal_bitwise": bool(torch.equal(normal, unpatched[task_id])),
           "noise_shapes": [list(t.shape) for t in noise.drawn], "cache_unchanged": {}, "executed_change": {}}

    masked = {}
    for name in FULL_MASKS:
        ablation.condition = name
        masked[name] = adapter.predict_action(request).actions
        row["cache_unchanged"][name] = same(cache.last, normal_cache)
        row["executed_change"][name] = float((masked[name] - normal)[:EXECUTED].abs().float().mean())

    ablation.condition = "normal"
    first_frame = replace(request, condition="first_frame")
    own = adapter.predict_action(first_frame).actions
    row["executed_change"]["first_frame"] = float((own - normal)[:EXECUTED].abs().float().mean())
    noise.give = action_noise
    matched = adapter.predict_action(first_frame).actions
    noise.give = None
    kv = [max(float((idm[:, :frame].float() - ff.float()).abs().max()) for idm, ff in zip(a, b))
          for a, b in zip(normal_cache, cache.last)]
    gap = (matched - masked["future_mask"]).abs().float()
    row["first_frame_vs_future_mask"] = {
        "first_frame_kv_shape": list(cache.last[0][0].shape), "kv_max_abs_diff": {"k": kv[0], "v": kv[1]},
        "action_max_abs_diff": float(gap.max()), "action_mean_abs_diff": float(gap.mean()),
        "bitwise": bool(torch.equal(matched, masked["future_mask"])),
    }
    rows.append(row)
    print(json.dumps(row), flush=True)

OUT.write_text(json.dumps(rows, indent=1))
ok = all(r["normal_bitwise"] and all(r["cache_unchanged"].values()) for r in rows)
print("CHECKS", "PASS" if ok else "FAIL", flush=True)
for name in (*FULL_MASKS, "first_frame"):
    print(name, round(sum(r["executed_change"][name] for r in rows) / len(rows), 4))
