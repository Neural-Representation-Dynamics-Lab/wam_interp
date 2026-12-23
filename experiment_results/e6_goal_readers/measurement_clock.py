"""An optional check for the clock of cached MuJoCo state in pinned LIBERO.

Restores a *recorded execution*. This is never an image-only measurement.
Use a scratch simulator. The returned geometry is read immediately, before
another call to forward dynamics, another step or a reset.
"""
from __future__ import annotations

from supervisor_inputs import physical, require


def restore_measurements(env, state, objects, *, cached):
    """Return object positions and sensor readings, without invoking reward."""
    import mujoco
    import numpy as np

    core = env.env
    model = env.sim.model._model
    require(model.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER, "Expected single-step Euler")
    require(len(state) == 1+model.nq+model.nv and np.isfinite(state).all(), "Invalid state")
    env.set_state(state)
    data = env.sim.data
    joints = data.qpos.copy()
    if cached:
        # Invert just the position update, respecting joint and quaternion types.
        # This is not an inverse integration of the velocities or full dynamics.
        before = joints.copy()
        mujoco.mj_integratePos(model, before, data.qvel, -float(model.opt.timestep))
        data.qpos[:] = before
    env.sim.forward()
    if cached:
        # Tests such as turning a knob read the integrated joint value directly.
        # Transform and collision queries use the already computed cache.
        data.qpos[:] = joints
    coordinates = np.stack([core.object_states_dict[n].get_geom_state()["pos"].copy() for n in objects])
    criteria = physical(core, core.parsed_problem["goal_state"])
    return coordinates, criteria
