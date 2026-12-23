"""LIBERO-specific task, simulator, and raw observation frontend.

This module contains benchmark mechanics only. It does not import a model
backend or resize/normalize observations for a particular model.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from wam_interp.types import EnvironmentObservation


LIBERO_DUMMY_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)
SETTLE_STEPS = 10   # no-op steps after shift_object moves an object, before its resting position is recorded


@dataclass(frozen=True)
class LiberoStep:
    observation: EnvironmentObservation
    reward: float
    done: bool
    success: bool
    info: Mapping[str, Any]


def get_benchmark_module():
    """Import the optional upstream simulator package only when evaluation starts."""
    try:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
    except ImportError as exc:
        raise RuntimeError(
            "LIBERO evaluation needs the upstream LIBERO repository and its "
            "MuJoCo/robosuite dependencies installed in this Python environment."
        ) from exc
    return benchmark, get_libero_path, OffScreenRenderEnv


def bddl_source_name(bddl_file: str) -> str:
    """BDDL file the simulator opens: LIBERO-Plus variants (``<base>_view_..._initstate_<n>``) map to ``<base>.bddl``."""
    if "_view_" in bddl_file and "_initstate_" in bddl_file:
        return bddl_file.split("_view_")[0] + ".bddl"
    return bddl_file


def _bddl_path(task: Any, get_libero_path) -> Path:
    folder = Path(get_libero_path("bddl_files")) / task.problem_folder
    if not (folder / bddl_source_name(task.bddl_file)).is_file():
        raise FileNotFoundError(
            f"LIBERO BDDL task file does not exist: {folder / bddl_source_name(task.bddl_file)}. "
            "Check the upstream LIBERO path configuration."
        )
    return folder / task.bddl_file


def goal_check(env: Any, task: Any):
    """Callable that is True once every goal predicate of ``task``'s BDDL holds in ``env``.

    For suites whose tasks share one scene (LIBERO-Goal), this scores another task's goal in the running episode.
    """
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    _, get_libero_path, _ = get_benchmark_module()
    path = _bddl_path(task, get_libero_path)
    goal = robosuite_parse_problem(str(path.with_name(bddl_source_name(path.name))))["goal_state"]
    inner = env.env
    return lambda: all(inner._eval_predicate(state) for state in goal)


def create_libero_environment(task: Any, resolution: int, seed: int | None):
    benchmark, get_libero_path, offscreen_render_env = get_benchmark_module()
    del benchmark
    bddl_path = _bddl_path(task, get_libero_path)

    env = offscreen_render_env(
        bddl_file_name=str(bddl_path),
        camera_heights=int(resolution),
        camera_widths=int(resolution),
    )
    if seed is not None:
        env.seed(int(seed))
    return env


def observation_from_libero(
    raw: Mapping[str, Any],
    *,
    instruction: str,
    metadata: Mapping[str, Any] | None = None,
) -> EnvironmentObservation:
    """Expose unmodified camera pixels and named raw robot state to any backend."""
    required = (
        "agentview_image",
        "robot0_eye_in_hand_image",
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise KeyError(f"LIBERO observation is missing fields: {missing}")

    return EnvironmentObservation(
        cameras={
            "agentview": raw["agentview_image"],
            "wrist": raw["robot0_eye_in_hand_image"],
        },
        state={
            "eef_position": raw["robot0_eef_pos"],
            "eef_quaternion": raw["robot0_eef_quat"],
            "gripper_position": raw["robot0_gripper_qpos"],
        },
        instruction=instruction,
        metadata=dict(metadata or {}),
    )


def reset_to_initial_state(
    env: Any,
    initial_state: Any,
    *,
    instruction: str,
    metadata: Mapping[str, Any],
) -> EnvironmentObservation:
    env.reset()
    raw = env.set_init_state(initial_state)
    return observation_from_libero(raw, instruction=instruction, metadata=metadata)


def step_libero(
    env: Any,
    action: Any,
    *,
    instruction: str,
    metadata: Mapping[str, Any],
) -> LiberoStep:
    result = env.step(action)
    if not isinstance(result, tuple):
        raise TypeError(f"LIBERO env.step must return a tuple, got {type(result).__name__}")
    if len(result) == 4:
        raw, reward, done, info = result
    elif len(result) == 5:
        raw, reward, terminated, truncated, info = result
        done = bool(terminated) or bool(truncated)
    else:
        raise ValueError(f"Expected 4- or 5-value env.step result, got {len(result)}")

    checker = getattr(env, "check_success", None)
    if callable(checker):
        success = bool(checker())
    else:
        info_success = info.get("success", False) if isinstance(info, Mapping) else False
        success = bool(info_success or float(reward) > 0.0)
    return LiberoStep(
        observation=observation_from_libero(
            raw, instruction=instruction, metadata=metadata
        ),
        reward=float(reward),
        done=bool(done),
        success=success,
        info=info if isinstance(info, Mapping) else {},
    )


def free_object_joint(env: Any):
    """(name, joint) of the task's first object of interest that has a free joint; regions and fixtures are skipped."""
    import numpy as np

    inner = env.env
    for name in (n for n in inner.obj_of_interest if n in inner.objects_dict):
        joints = inner.objects_dict[name].joints
        if joints and np.size(inner.sim.data.get_joint_qpos(joints[-1])) == 7:
            return name, joints[-1]
    raise ValueError(f"no object of interest with a free joint among {list(inner.obj_of_interest)}")


def shift_object(env: Any, offset, *, instruction: str, metadata: Mapping[str, Any]):
    """Move the task's first object of interest that has a free joint by ``offset`` (world xyz, m), run
    ``SETTLE_STEPS`` no-op steps, and return (observation, record). The record keeps the object's name and its
    position before the move and after settling, so a move blocked by another object shows up in the data."""
    import numpy as np

    sim = env.env.sim
    name, joint = free_object_joint(env)
    q = np.array(sim.data.get_joint_qpos(joint), np.float64)
    before = q[:3].copy()
    q[:3] += np.asarray(offset, np.float64)
    sim.data.set_joint_qpos(joint, q)
    sim.data.set_joint_qvel(joint, np.zeros(6))
    sim.forward()
    for _ in range(SETTLE_STEPS):
        observation = step_libero(env, LIBERO_DUMMY_ACTION, instruction=instruction, metadata=metadata).observation
    after = np.array(sim.data.get_joint_qpos(joint)[:3], np.float64)
    return observation, {"object": name, "offset": [float(v) for v in offset], "before": before.tolist(),
                         "after": after.tolist()}


def initial_states_for_task(task_suite: Any, task_id: int):
    """Load LIBERO's fixed simulator states for this task."""
    import torch

    _, get_libero_path, _ = get_benchmark_module()
    task = task_suite.get_task(int(task_id))
    path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    # torch>=2.6 rejects these pickled numpy arrays unless weights_only=False
    return torch.load(path, weights_only=False)


@lru_cache(maxsize=1)
def _native_data_copy():
    import ctypes
    import os

    import mujoco

    # The 3.3.2 wheel exports mj_copyData in its C library without a Python binding.
    library = Path(mujoco.__file__).with_name("mujoco.dll") if os.name == "nt" else mujoco._functions.__file__
    copy_data = ctypes.CDLL(str(library)).mj_copyData
    copy_data.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    copy_data.restype = ctypes.c_void_p
    return copy_data


def _copy_sim_data(dest, model, src):
    import mujoco

    if hasattr(mujoco, "mj_copyData"):
        mujoco.mj_copyData(dest, model, src)
    else:
        _native_data_copy()(dest._address, model._address, src._address)


def snapshot_state(env: Any):
    """Exact simulator state: a full MjData copy plus the state robosuite keeps outside MuJoCo (gripper action,
    controller goals, step counters, observable timers). Physics and rendering resume identically after
    ``restore_state``; reset + set_init_state does not (it drops the solver warm start)."""
    import copy

    import mujoco
    import numpy as np

    inner = env.env
    model, data = inner.sim.model._model, inner.sim.data._data
    saved = mujoco.MjData(model)
    _copy_sim_data(saved, model, data)
    objs = [inner, *inner.robots, *[r.controller for r in inner.robots], *[r.gripper for r in inner.robots],
            *inner._observables.values()]
    keep = (np.ndarray, np.generic, int, float, bool)
    return saved, [(o, {k: copy.deepcopy(v) for k, v in vars(o).items() if isinstance(v, keep)}) for o in objs]


def restore_state(env: Any, snapshot) -> None:
    import copy

    inner = env.env
    saved, attrs = snapshot
    _copy_sim_data(inner.sim.data._data, inner.sim.model._model, saved)
    for obj, values in attrs:
        for key, value in values.items():
            setattr(obj, key, copy.deepcopy(value))


def render_observation(env: Any, *, instruction: str, metadata: Mapping[str, Any]) -> EnvironmentObservation:
    """Observation of the current simulator state without stepping (after restore_state or a render-only edit).
    No mj_forward: robosuite renders right after sim.step, with body poses one substep behind qpos; forwarding
    would move them and the render would no longer match the stepped observation."""
    return observation_from_libero(env.env._get_observations(force_update=True), instruction=instruction,
                                   metadata=metadata)
