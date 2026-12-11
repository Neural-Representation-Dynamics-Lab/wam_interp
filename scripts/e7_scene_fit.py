"""Recover simulator states from imagined Fast-WAM frames by searching for the poses whose render matches them.

The joint positions are searched in blocks: the arm with the gripper fingers, each free body (a position offset
and a rotation applied to its orientation), and each other joint (fixture hinges and slides). A free body that
both fingers touch moves rigidly with the end effector while the arm is searched. Each block is searched by
Nelder-Mead from the current state, on the mean absolute difference between the frame and the render of the
state as one paired-camera frame, and keeps its result only if that lowers the difference. The search runs on
shrunk frames first; at each size the robot is searched, then the other blocks, but only those that one step along
one of their position axes already brings closer, and at full size the robot once more. Renders go through the
scene's own observation path, without sensor noise.
"""

import time

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from e7_fastwam_rescue import gl_context, own_numpy_state
from wam_interp.models.fastwam.libero_adapter import _center_crop_resize, _rotate_180

ARM_STEP = 0.05  # radians per search unit for the arm joints
FINGER_STEP = 0.005  # metres per search unit for the gripper fingers
POSITION_STEP = 0.01  # metres per search unit for a free body's position
ROTATION_STEP = 0.05  # radians per search unit for a free body's rotation
JOINT_STEP = 0.05  # radians or metres per search unit for other joints
SHRINK = (4, 2, 1)  # factors the frames are shrunk by, one search pass each, coarse first
FINGERS = ({"gripper0_leftfinger", "gripper0_finger_joint1_tip"},
           {"gripper0_rightfinger", "gripper0_finger_joint2_tip"})


def paired_frame(agentview, wrist):
    """One frame of paired_camera_clip."""
    return np.concatenate([_center_crop_resize(_rotate_180(v), width=224, height=224) for v in (agentview, wrist)],
                          axis=1)


def frame_difference(frame, target):
    return float(np.abs(frame.astype(np.int16) - target).mean())


def shrink(frame, factor):
    if factor == 1:
        return frame
    return cv2.resize(frame, (frame.shape[1] // factor, frame.shape[0] // factor), interpolation=cv2.INTER_AREA)


def turned(turn, quaternion):
    """A MuJoCo (w first) quaternion rotated by turn."""
    return (turn * Rotation.from_quat(quaternion, scalar_first=True)).as_quat(scalar_first=True)


def apart(scene, states, others):
    """Per state, how far the end effector, the fingers and the furthest moved object are from those in others."""
    ours, theirs = (np.stack([scene.features(state) for state in x]) for x in (states, others))
    objects = np.linalg.norm((ours[:, 5:] - theirs[:, 5:]).reshape(len(ours), -1, 3), axis=2)
    return {"end_effector_m": np.linalg.norm(ours[:, :3] - theirs[:, :3], axis=1).tolist(),
            "fingers_m": np.abs(ours[:, 3:5] - theirs[:, 3:5]).max(axis=1).tolist(),
            "objects_m": objects.max(axis=1).tolist()}


class Block:
    """Some of the joint positions, moved by a search vector in units of the block's step sizes."""

    def __init__(self, name, address, steps, body=None):
        self.name, self.address, self.steps, self.body = name, np.asarray(address), np.asarray(steps), body

    @property
    def size(self):
        return len(self.steps)

    def apply(self, qpos, x):
        moved = qpos.copy()
        if self.body is None:
            moved[self.address] += x * self.steps
        else:
            moved[self.address[:3]] += x[:3] * self.steps[:3]
            moved[self.address[3:]] = turned(Rotation.from_rotvec(x[3:] * self.steps[3:]), qpos[self.address[3:]])
        return moved


def joint_blocks(model, robot):
    arm, fingers = list(robot._ref_joint_pos_indexes), list(robot._ref_gripper_joint_pos_indexes)
    blocks = [Block("robot", arm + fingers, [ARM_STEP] * len(arm) + [FINGER_STEP] * len(fingers))]
    for joint in range(model.njnt):
        address, kind = model.jnt_qposadr[joint], model.jnt_type[joint]
        if address in arm + fingers:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            steps = [POSITION_STEP] * 3 + [ROTATION_STEP] * 3
            blocks.append(Block(name, range(address, address + 7), steps, body=model.jnt_bodyid[joint]))
        elif kind in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            blocks.append(Block(name, [address], [JOINT_STEP]))
        else:
            raise ValueError(f"{name}: unsupported joint type {kind}")
    return blocks


class SceneFit:
    """Searches the scene copy's joint positions for states whose renders match target frames."""

    def __init__(self, scene, *, evaluations):
        self.scene, self.evaluations = scene, evaluations
        inner = scene.env.env
        self.sim, self.robot = inner.sim, inner.robots[0]
        self.model, self.data = self.sim.model._model, self.sim.data._data
        self.blocks = joint_blocks(self.model, self.robot)
        self.qpos = slice(1, 1 + self.model.nq)  # flattened state: time, qpos, qvel
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(self.model.nbody)]
        self.fingers = [{b for b, name in enumerate(names) if name in side} for side in FINGERS]
        self.linear = np.ones(1 + self.model.nq + self.model.nv, dtype=bool)  # state entries that add linearly
        for block in self.blocks:
            if block.body is not None:
                self.linear[1 + block.address[3:]] = False
        self.renders = 0

    def render(self, state):
        self.renders += 1
        obs = self.scene.env.regenerate_obs_from_state(state)
        return paired_frame(obs["agentview_image"], obs["robot0_eye_in_hand_image"])

    def with_qpos(self, state, qpos):
        moved = state.copy()
        moved[self.qpos] = qpos
        return moved

    def held(self, state):
        """The free bodies both fingers touch in state."""
        self.sim.set_state_from_flattened(state)
        self.sim.forward()
        touched = [set(), set()]
        for contact in self.data.contact[:self.data.ncon]:
            a, b = self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2]
            for finger, other in ((a, b), (b, a)):
                for side, fingers in enumerate(self.fingers):
                    if finger in fingers:
                        touched[side].add(self.model.body_rootid[other])
        return [b for b in self.blocks if b.body is not None and b.body in touched[0] & touched[1]]

    def end_effector(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        site = self.robot.eef_site_id
        return self.data.site_xpos[site].copy(), Rotation.from_matrix(self.data.site_xmat[site].reshape(3, 3))

    def carry(self, before, after, held):
        """after, with the held bodies moved rigidly with the end effector from where it is in before."""
        (p0, r0), (p1, r1) = self.end_effector(before), self.end_effector(after)
        turn = r1 * r0.inv()
        moved = after.copy()
        for block in held:
            position, orientation = block.address[:3], block.address[3:]
            moved[position] = p1 + turn.apply(before[position] - p0)
            moved[orientation] = turned(turn, before[orientation])
        return moved

    def difference(self, state, target, factor):
        return frame_difference(shrink(self.render(state), factor), target)

    def worth_searching(self, block, state, target, factor, best):
        qpos = state[self.qpos]
        for axis in range(min(block.size, 3)):
            for sign in (1, -1):
                x = np.zeros(block.size)
                x[axis] = sign
                if self.difference(self.with_qpos(state, block.apply(qpos, x)), target, factor) < best - 0.01:
                    return True
        return False

    def search(self, block, state, target, factor, best):
        qpos = state[self.qpos]
        held = self.held(state) if block.name == "robot" else []
        if block.name != "robot" and not self.worth_searching(block, state, target, factor, best):
            return state, best

        def move(x):
            moved = block.apply(qpos, x)
            return self.carry(qpos, moved, held) if held else moved

        result = minimize(lambda x: self.difference(self.with_qpos(state, move(x)), target, factor),
                          np.zeros(block.size), method="Nelder-Mead",
                          options={"initial_simplex": np.vstack([np.zeros(block.size), np.eye(block.size)]),
                                   "maxfev": self.evaluations * block.size, "xatol": 0.05, "fatol": 0.01})
        if result.fun < best:
            return self.with_qpos(state, move(result.x)), float(result.fun)
        return state, best

    def fit(self, target, starts):
        """The state found for one target frame from the best of the start states, and a record of the search."""
        began, renders = time.perf_counter(), self.renders
        start_differences = [frame_difference(self.render(s), target) for s in starts]
        chosen = int(np.argmin(start_differences))
        state, (robot, *others) = starts[chosen].copy(), self.blocks
        for factor in SHRINK:
            small = shrink(target, factor)
            best = self.difference(state, small, factor)
            for block in [robot, *others] + [robot] * (factor == 1):
                state, best = self.search(block, state, small, factor, best)
        return state, {"start": chosen, "start_difference": start_differences[chosen], "difference": best,
                       "renders": self.renders - renders, "seconds": time.perf_counter() - began}

    def fit_frames(self, targets, realized):
        """States for the imagined frames 1 to 8. realized holds the states the chunk reaches at frames 0 to 8.
        Each search starts from whichever candidate renders closest to the target. The candidates are the nine
        realized states, since the imagined motion can lead or lag the real one, and from frame 2 on also the
        previous frame's state and that state moved by the realized motion between the two frames (free-body
        orientations kept). A record's start indexes this list."""
        gl_context(self.scene.env).make_current()
        try:
            with own_numpy_state():
                states, records = [], []
                for k, target in enumerate(targets, start=1):
                    starts = list(realized)
                    if states:
                        starts += [states[-1], states[-1] + (realized[k] - realized[k - 1]) * self.linear]
                    state, record = self.fit(target, starts)
                    states.append(state)
                    records.append(record)
            return np.stack(states), records
        finally:
            gl_context(self.scene.live).make_current()
