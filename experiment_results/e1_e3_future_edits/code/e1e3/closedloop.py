"""Full episodes: the policy sees the scene, acts, and sees it again, until the task is solved or time is up.

The loop is the repository's run_libero_episode, with one difference: a camera frame is rendered only when the policy
will see it. The frames, actions and outcomes are the same (tests/test_episodes.py), and most of the CPU time is gone.
"""
import time

import numpy as np

from .models import observation
from .scenes import FORMATS

# action_horizon, steps executed before the next call, warm-up steps, step limit: E7's settings for Fast-WAM and
# OpenWAM, the model card's for LingBot-VA (src/models/*/README.md).
SETTINGS = {
    "fastwam": {"horizon": 32, "replan": 10, "wait": 30, "max_steps": 700, "options": {"condition": "idm"}},
    "lingbot_va": {"horizon": 16, "replan": 16, "wait": 5, "max_steps": 796, "options": {}},
    "openwam": {"horizon": 32, "replan": 10, "wait": 30, "max_steps": 700, "options": {}}}


def episode_seed(base, task_id, trial):
    return base + task_id * 1_000_003 + trial


def native(policy, seen, seed):
    """The policy's own chunk, called as the repository's loop does -> commands [steps, 7]."""
    from wam_interp.types import InferenceRequest

    rules, adapter = SETTINGS[policy.name], policy.adapter
    options = {**adapter.inference_defaults(), **rules["options"], "seed": seed}
    request = InferenceRequest(adapter.prepare_observation(seen), action_horizon=rules["horizon"], **options)
    result = adapter.predict_action(request)
    return np.asarray(adapter.postprocess_actions(result.actions, environment="libero"), np.float64).reshape(-1, 7)


def standing(eef, quiet):
    """Has the hand stayed at one place for the last quiet["steps"] steps, within quiet["metres"] along every axis?"""
    last = np.array(eef[-quiet["steps"] - 1:])
    return len(last) > quiet["steps"] and float((last.max(0) - last.min(0)).max()) < quiet["metres"]


def episode(policy, scene, base, seed, *, look=None, future=None, limit=None, quiet=None):
    """One episode from ``base`` -> (summary, arrays). ``look`` changes how the real scene looks. ``future`` decides
    the video the policy acts on (None: its own, see success.PlanFuture). ``quiet``: end an episode in which the hand no
    longer moves (see ``standing``); it counts as not solved."""
    rules, adapter = SETTINGS[policy.name], policy.adapter
    limit = min(limit or rules["max_steps"], rules["max_steps"])
    every = policy.name == "lingbot_va"  # it also reads every frame in between
    size = FORMATS[policy.form][0]
    wanted = {"live": (look or {}, size)}
    if future is not None and future.look != (look or {}):
        wanted["zero"] = (future.look, size)  # the first frame of the clip it will be shown
    began, thinking = time.perf_counter(), []
    noisy = lambda shot, step: {key: images if wanted[key][0].get("normal") else scene.spoil(
        images, seed + 7919 * (step + 1)) for key, images in shot.items()}
    shot, proprio = scene.observe(base, wanted)
    shot = noisy(shot, 0)
    seen = observation(shot["live"], proprio, scene.instruction)
    scene.load(base.after)
    if every:
        adapter.begin_episode(seen)
    eef, objects, turns, commands = [scene.eef()], [scene.object_positions()], [scene.object_quaternions()], []
    solved = scene.solved()
    while not solved and len(commands) < limit and not (quiet and standing(eef, quiet)):
        call, tick = len(thinking), time.perf_counter()
        if future is None:
            chunk = native(policy, seen, seed + call)
        else:
            chunk = future.decide(policy, scene, seen, shot.get("zero", shot["live"]), seed + call, call)
        thinking.append(time.perf_counter() - tick)
        chunk = chunk[:min(rules["replan"], limit - len(commands))]
        if not np.isfinite(chunk).all():
            raise ValueError("The policy returned commands that are not finite")
        for i, command in enumerate(chunk):
            visible = every or i == len(chunk) - 1
            shot = {}
            scene.step(command, (lambda: shot.update(scene.shots(wanted))) if visible else None)
            commands.append(command)
            eef.append(scene.eef())
            objects.append(scene.object_positions())
            turns.append(scene.object_quaternions())
            if visible:
                shot = noisy(shot, len(commands))
                seen = observation(shot["live"], scene.robot_state(), scene.instruction)
                if future is not None:
                    future.saw(shot.get("zero", shot["live"]))
            if every:
                adapter.observe_step(seen, command)
            solved = scene.solved()
            if solved:
                break
    arrays = {"eef": np.stack(eef), "objects": np.stack(objects), "turns": np.stack(turns),
              "commands": np.array(commands).reshape(-1, 7)}
    summary = {"seed": seed, "success": solved, "steps": len(commands), "calls": len(thinking),
               "seconds": time.perf_counter() - began, "model_seconds": float(np.sum(thinking)),
               "objects": scene.objects, "closings": closings(arrays)}
    if quiet and not solved and len(commands) < limit:
        summary["stood_still"] = True
    if future is not None:
        arrays.update(future.kept())
        summary["future"] = future.report()
    return summary, arrays


def closings(arrays, most=8):
    """Each time the fingers start to close: the step, where the hand is, and where every object is."""
    grip = arrays["commands"][:, 6] > 0
    starts = np.flatnonzero(grip & ~np.r_[False, grip[:-1]])[:most]
    return [{"step": int(i), "hand": arrays["eef"][i].round(5).tolist(), "objects": arrays["objects"][i].round(5).tolist()}
            for i in starts]


def small(arrays):
    """Single precision for the files that are sent back."""
    return {key: np.asarray(value, np.float32) if np.asarray(value).dtype.kind == "f" else value
            for key, value in arrays.items()}
