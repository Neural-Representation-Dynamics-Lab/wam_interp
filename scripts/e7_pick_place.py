"""A scripted pick and place for the E7 scripted-future arm.

PickPlace takes every decision from the current simulator state, so it can start from any state of an episode
and be rebuilt at every call: with the object on the table it moves above it, descends, closes and lifts; with
the object in the gripper it carries it over its goal region, lowers it and lets go. Narrow objects are grasped
from above across their body, objects wider than the gripper (the mugs) by the rim, beside the handle, where
Fast-WAM takes them, and the moka pots by the root of the handle, as Fast-WAM does. In the moka pot tasks the
script is for the pot Fast-WAM fails on, from when it has done what it does first (AFTER). With --rim-grasp
opposite the mugs are taken as in the first arm B runs: on the side away from the handle, 1.8 cm deep, the hand
coming down beside the rim and sliding in when something is in its way.

Run alone it checks the script from evaluation starts, without a model: the reset and warm-up of the runner,
then the script for the task's object (correct) and for an object the task does not use (wrong), rebuilt every
--replan-steps steps. A run passes if the object is placed within --max-steps, still placed 20 steps later,
and no other object has moved more than 2 cm. In the moka pot tasks it starts instead from the first state of
Fast-WAM's own rollout (--rollouts) in which the step before is done, and has no wrong arm.

    python scripts/e7_pick_place.py --seed 52 --task-ids 142 311 --output-dir results/e7_scripted_check
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

import e7_future_ablation as e7
from wam_interp.evaluations._libero_rollout import LIBERO_DUMMY_ACTION, _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark, initial_states_for_variant

POSITION_SCALE, ROTATION_SCALE = 0.05, 0.5  # metres and radians per unit of the OSC_POSE action
# Fast-WAM's own actions in its successful rollouts of these tasks: 90th and 99th percentile.
POSITION_CAP, ROTATION_CAP = 0.75, 0.1
OPEN, CLOSE = -1.0, 1.0
MAX_WIDTH = 0.07  # widest body grasped across; the fingers open to 7.8 cm
FINGERTIP = 0.012  # the fingers reach this far below the grip site
HAND_BOTTOM, HAND_LENGTH, HAND_WIDTH = 0.026, 0.105, 0.035  # the hand above the grip site, and its half sizes
PAD_DEPTH = 0.03  # grip site below the object's top in a body grasp
# A rim grasp goes where Fast-WAM grasps the white mug by its wall (101 of its 150 successful grasps, most others
# take the handle): a median 36 degrees counterclockwise from the handle seen from above, 3.1 cm below the top.
RIM_FROM_HANDLE, RIM_DEPTH = np.radians(36.0), 0.031
OPPOSITE_DEPTH = 0.018  # of the rim grasp away from the handle
RIM_GRASPS = ("beside", "opposite")
# Fast-WAM grasps the moka pot at the root of its handle (a pad on the handle in 90 of its 124 grasps in successful
# rollouts of tasks 2 and 8): the grip site a median 4.6 cm toward the handle and 4.2 cm above the pot's centre,
# in the pot's frame, the fingers closing across the handle.
HANDLE_GRIP = {"moka_pot": np.array([0.0, 0.046, 0.042])}
# Where Fast-WAM puts the second moka pot on the stove, from the centre of the cook region (median of 41).
SECOND_SPOT = np.array([0.05, 0.04])
CLEARANCE, RELEASE = 0.03, 0.01  # above the other objects while moving, above the region when letting go
XY_TOLERANCE, Z_TOLERANCE, YAW_TOLERANCE = 0.008, 0.006, 0.1

# The object Fast-WAM itself places first in each task (in the moka pot tasks the pot it fails on), and an object
# of the scene the task does not use (None: no wrong arm).
OBJECTS = {
    "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket":
        ("alphabet_soup_1", "tomato_sauce_1"),
    "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket":
        ("alphabet_soup_1", "ketchup_1"),
    "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket":
        ("cream_cheese_1", "tomato_sauce_1"),
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate":
        ("porcelain_mug_1", "red_coffee_mug_1"),
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate":
        ("porcelain_mug_1", "red_coffee_mug_1"),
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it": ("moka_pot_1", None),
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove": ("moka_pot_1", None),
}
# What Fast-WAM does first in the moka pot tasks, every time it succeeds; the script starts once it holds.
AFTER = {
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it": ("turnon", "flat_stove_1"),
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove": ("on", "moka_pot_2", "flat_stove_1_cook_region"),
}
SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def scripted_objects(task_name):
    for name, objects in OBJECTS.items():
        if task_name.startswith(name):
            return objects
    raise ValueError(f"{task_name} has no scripted objects")


def scripted_after(task_name):
    """The predicate that has to hold before the script starts, or None."""
    return next((goal for name, goal in AFTER.items() if task_name.startswith(name)), None)


def scripted_goal(env, task_name, wrong=False):
    """The BDDL predicate the scripted object must end in: the task's own for its first object, and the same
    region for the wrong object."""
    first, unused = scripted_objects(task_name)
    if wrong and unused is None:
        raise ValueError(f"{task_name} has no wrong object")
    predicate, _, region = next(goal for goal in env.env.parsed_problem["goal_state"] if goal[1] == first)
    return predicate, unused if wrong else first, region


def capped(vector, cap):
    largest = np.abs(vector).max()
    return vector if largest <= cap else vector * (cap / largest)


def horizontal(vector):
    flat = np.array([vector[0], vector[1], 0.0])
    return flat / np.linalg.norm(flat)


class PickPlace:
    def __init__(self, env, goal, rim_grasp="beside"):
        if rim_grasp not in RIM_GRASPS:
            raise ValueError(f"Unknown rim grasp {rim_grasp!r}")
        self.env, self.goal, self.obj, self.rim_grasp = env.env, tuple(goal), goal[1], rim_grasp
        self.model, self.data = self.env.sim.model._model, self.env.sim.data._data
        self.robot = self.env.robots[0]
        self.roots = {self.env.obj_body_id[name]: name for name in self.env.objects_dict}
        self.geoms = {name: [] for name in self.env.objects_dict}
        for geom in range(self.model.ngeom):
            name = self.owner(self.model.geom_bodyid[geom])
            if name is not None and self.model.geom_contype[geom]:
                self.geoms[name].append(geom)
        self.hand = {self.env.sim.model.geom_name2id(name) for name in self.robot.gripper.contact_geoms}
        region = goal[2]
        self.container = region if region in self.geoms else self.owner(
            self.model.site_bodyid[self.env.sim.model.site_name2id(region)])
        if self.container is None:  # the region of a fixture, the stove: its geoms count like an object's
            self.roots.update({self.env.obj_body_id[name]: name for name in self.env.fixtures_dict})
            self.container = self.owner(self.model.site_bodyid[self.env.sim.model.site_name2id(region)])
            self.geoms[self.container] = [geom for geom in range(self.model.ngeom) if self.model.geom_contype[geom]
                                          and self.owner(self.model.geom_bodyid[geom]) == self.container]

    def owner(self, body):
        """The object a body belongs to, or None."""
        while body != 0 and body not in self.roots:
            body = self.model.body_parentid[body]
        return self.roots.get(body)

    def box(self, geom):
        """World corners of the box around a geom."""
        centre, half = self.model.geom_aabb[geom, :3], self.model.geom_aabb[geom, 3:]
        return (SIGNS * half + centre) @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom]

    def corners(self, name):
        """The box corners of every collision geom of an object."""
        return np.concatenate([self.box(geom) for geom in self.geoms[name]])

    def pose(self, name):
        body = self.env.obj_body_id[name]
        return self.data.xpos[body], self.data.xmat[body].reshape(3, 3)

    def holding(self, name):
        return self.env._check_grasp(gripper=self.robot.gripper, object_geoms=self.env.objects_dict[name])

    def touches(self, name):
        """Whether the object touches the gripper, and whether it touches anything else."""
        own, hand, other = set(self.geoms[name]), False, False
        for contact in self.data.contact:
            pair = {contact.geom1, contact.geom2}
            if len(pair & own) == 1:
                hand, other = hand or bool(pair & self.hand), other or not pair & self.hand
        return hand, other

    def carried(self, name):
        """Comes along with the hand: grasped between the pads, or caught on the gripper and resting on nothing
        (Fast-WAM leaves mugs jammed between its open fingers)."""
        hand, other = self.touches(name)
        return self.holding(name) or (hand and not other)

    def placed(self):
        """In its region and let go; the predicate alone also holds for an object still carried into the basket."""
        return bool(self.env._eval_predicate(list(self.goal))) and not self.carried(self.obj)

    def opening(self):
        left, right = self.data.qpos[self.robot._ref_gripper_joint_pos_indexes]
        return left - right

    def distance(self):
        """Horizontal distance of the object from the centre of its region."""
        return float(np.linalg.norm(self.pose(self.obj)[0][:2] - self.region()[0]))

    def clear(self):
        """Height that clears every other object."""
        return max(self.corners(name)[:, 2].max() for name in self.geoms if name != self.obj) + CLEARANCE

    def action(self):
        site = self.robot.eef_site_id
        eef, frame = self.data.site_xpos[site], self.data.site_xmat[site].reshape(3, 3)
        if self.carried(self.obj):
            target, axis, grip = self.place(eef)
        elif self.placed() and self.touches(self.obj)[0]:  # set down but still on the hand: rising would lift it
            target, axis, grip = eef, None, OPEN
        elif self.placed() or any(self.carried(name) for name in self.env.objects_dict if name != self.obj):
            target, axis, grip = np.r_[eef[:2], self.clear() + FINGERTIP], None, OPEN
        else:
            target, axis, grip = self.pick(eef, frame)
        return np.r_[capped((target - eef) / POSITION_SCALE, POSITION_CAP), self.turn(frame, axis), grip]

    def turn(self, frame, axis):
        """Rotation part of the action: fingers pointing down and closing along axis, or along their current
        direction if axis is None."""
        closing = horizontal(frame[:, 0])
        if axis is not None:
            closing = axis if axis @ closing >= 0 else -axis
        down = np.array([0.0, 0.0, -1.0])
        wanted = np.column_stack([closing, np.cross(down, closing), down])
        quat, vector = np.empty(4), np.empty(3)
        mujoco.mju_mat2Quat(quat, (wanted @ frame.T).ravel())
        mujoco.mju_quat2Vel(vector, quat, 1.0)
        return capped(vector / ROTATION_SCALE, ROTATION_CAP)

    def pick(self, eef, frame):
        point, axis, slide = self.grasp(frame)
        closing = horizontal(frame[:, 0]) if axis is None else axis
        entry = point + self.sidestep(point, closing, eef) if slide else point
        travel = self.clear() + FINGERTIP
        if self.obj.rsplit("_", 1)[0] in HANDLE_GRIP:  # the handle is below the pot's top: pass over the pot too
            travel = max(travel, self.corners(self.obj)[:, 2].max() + CLEARANCE + FINGERTIP)
        low = eef[2] < travel - 0.01
        off = np.linalg.norm(point[:2] - eef[:2])
        turned = abs(closing @ horizontal(frame[:, 0])) > np.cos(YAW_TOLERANCE)
        if turned and abs(eef[2] - point[2]) < Z_TOLERANCE and off < np.linalg.norm(entry - point) + 2 * XY_TOLERANCE:
            if off >= XY_TOLERANCE:
                # slide in along the gap between the fingers: line up with it first
                behind = (eef - point) @ closing
                return (eef - behind * closing if abs(behind) > 0.003 else point), axis, OPEN
            if self.opening() < 0.004:  # closed on nothing
                return np.r_[eef[:2], travel], axis, OPEN
            return point, axis, CLOSE
        over = turned and np.linalg.norm(entry[:2] - eef[:2]) < (2 if low else 1) * XY_TOLERANCE
        if over and (low or self.opening() > MAX_WIDTH):
            return entry, axis, OPEN
        if low and not over:
            return np.r_[eef[:2], travel], axis, OPEN
        return np.r_[entry[:2], travel], axis, OPEN

    def sidestep(self, point, closing, eef):
        """How far across the closing direction the hand has to come down so that it misses the objects standing
        more than 1 cm higher than its underside will be at the grasp. From there it slides in at grasp height,
        so the shorter way round is taken; the arm's own side counts as 1 cm shorter, which keeps the choice from
        flipping on the way down."""
        across = np.cross([0.0, 0.0, 1.0], closing)
        blocked = []
        for name in self.geoms:
            corners = self.corners(name)
            if name == self.obj or corners[:, 2].max() < point[2] + HAND_BOTTOM + 0.01:
                continue
            along, side = (corners - point) @ closing, (corners - point) @ across
            if along.min() < HAND_LENGTH and along.max() > -HAND_LENGTH:
                blocked.append((side.min() - HAND_WIDTH, side.max() + HAND_WIDTH))
        if not any(low < 0 < high for low, high in blocked):
            return np.zeros(3)
        edges = [edge for interval in blocked for edge in interval
                 if not any(low < edge < high for low, high in blocked)]
        here = (eef - point) @ across
        return min(edges, key=lambda edge: abs(edge) - 0.01 * (edge * here > 0)) * across

    def grasp(self, frame):
        """Where the grip site goes to grasp the object, the direction the fingers close along (None: any), and
        whether the hand may come down beside it and slide in, which a rim grasp beside the handle or a handle
        grasp may not."""
        position, matrix = self.pose(self.obj)
        handle = HANDLE_GRIP.get(self.obj.rsplit("_", 1)[0])
        if handle is not None:
            return position + matrix @ handle, horizontal(matrix[:, 0]), False
        corners = self.corners(self.obj)
        local = (corners - position) @ matrix
        low, high = local.min(0), local.max(0)
        top, bottom = corners[:, 2].max(), corners[:, 2].min()
        up = int(np.argmax(np.abs(matrix[2])))
        sides = [axis for axis in range(3) if axis != up]
        widths = (high - low)[sides]
        if widths.min() > MAX_WIDTH:
            return self.rim(position, matrix, top, frame)
        centre = position + matrix @ ((low + high) / 2)
        height = max(top - PAD_DEPTH, bottom + FINGERTIP + 0.003)
        if widths.max() <= MAX_WIDTH and abs(widths[0] - widths[1]) < 0.005:
            return np.r_[centre[:2], height], None, True
        closing = horizontal(frame[:, 0])
        fits = [horizontal(matrix[:, axis]) for axis, width in zip(sides, widths) if width <= MAX_WIDTH]
        return np.r_[centre[:2], height], max(fits, key=lambda axis: abs(axis @ closing)), True

    def rim(self, position, matrix, top, frame):
        """A point on the wall of an upright cup, RIM_FROM_HANDLE from the handle, with the fingers closing across
        the wall. The wall is the geoms that reach the top, the handle those outside it; without a handle the
        fingers close across the wall along their current direction. The opposite grasp closes along that direction
        too, on the side away from the handle."""
        centres = np.array([(self.data.geom_xpos[geom] - position) @ matrix for geom in self.geoms[self.obj]])
        tops = np.array([self.box(geom)[:, 2].max() for geom in self.geoms[self.obj]])
        wall = tops > top - 0.004
        axis = centres[wall, :2].mean(0)
        radius = np.linalg.norm(centres[wall, :2] - axis, axis=1).mean()
        outside = np.linalg.norm(centres[:, :2] - axis, axis=1) > radius + 0.008
        opposite = self.rim_grasp == "opposite"
        side = horizontal(frame[:, 0])
        if outside.any():
            handle = matrix @ np.r_[centres[outside, :2].mean(0) - axis, 0.0]
            if opposite:
                side = -side if side @ handle > 0 else side
            else:
                handle = horizontal(handle)
                cos, sin = np.cos(RIM_FROM_HANDLE), np.sin(RIM_FROM_HANDLE)
                side = np.array([cos * handle[0] - sin * handle[1], sin * handle[0] + cos * handle[1], 0.0])
        point = position + matrix @ np.r_[axis, 0.0] + radius * side
        return np.r_[point[:2], top - (OPPOSITE_DEPTH if opposite else RIM_DEPTH)], side, opposite

    def region(self):
        """Where the object's body has to be, and the top of what it is put in or on. On the stove with the other
        moka pot already on it, the spot where Fast-WAM puts the second pot."""
        name = self.goal[2]
        if name in self.geoms:
            centre = self.pose(name)[0]
        else:
            site = self.env.sim.model.site_name2id(name)
            centre = self.data.site_xpos[site]
            if self.container in self.env.fixtures_dict and any(
                    self.env._eval_predicate([self.goal[0], other, name])
                    for other in self.env.objects_dict if other != self.obj):
                centre = centre + self.data.site_xmat[site].reshape(3, 3)[:, :2] @ SECOND_SPOT
        return centre[:2], self.corners(self.container)[:, 2].max()

    def place(self, eef):
        hang = eef[2] - self.corners(self.obj)[:, 2].min()
        centre, top = self.region()
        goal = centre + eef[:2] - self.pose(self.obj)[0][:2]
        carry, release = self.clear() + hang, top + RELEASE + hang
        low = eef[2] < carry - 0.01
        if np.linalg.norm(goal - eef[:2]) < (2 if low else 1) * XY_TOLERANCE:
            if eef[2] - release >= Z_TOLERANCE:
                return np.r_[goal, release], None, CLOSE
            # let go; an object that stays on the open gripper is lowered until it rests
            return np.r_[goal, release - 2 * RELEASE * (self.opening() > MAX_WIDTH)], None, OPEN
        if low:
            return np.r_[eef[:2], carry], None, CLOSE
        return np.r_[goal, carry], None, CLOSE


def first_after(env, states, after):
    """Index of the first saved state of an episode in which the predicate holds."""
    sim = env.env.sim
    for index, state in enumerate(states):
        sim.set_state_from_flattened(state)
        sim.forward()
        if env.env._eval_predicate(list(after)):
            return index
    raise ValueError(f"{' '.join(after)} never holds in this rollout")


def check(env, goal, replan_steps, max_steps, rim_grasp="beside"):
    """Run the script alone from the current state. Returns the record and the actions and states of the run."""
    inner = env.env
    start = {name: inner.sim.data.body_xpos[body].copy() for name, body in inner.obj_body_id.items()
             if name in inner.objects_dict}
    actions, states, placed_at, script = [], [env.get_sim_state()], None, None
    for step in range(max_steps):
        if step % replan_steps == 0:
            script = PickPlace(env, goal, rim_grasp)
        if placed_at is None and script.placed():
            placed_at = step
        if placed_at is not None and step >= placed_at + 20:
            break
        action = script.action()
        env.step(action)
        actions.append(action)
        states.append(env.get_sim_state())
    moved = {name: float(np.linalg.norm(inner.sim.data.body_xpos[inner.obj_body_id[name]] - position))
             for name, position in start.items() if name != goal[1]}
    stays = placed_at is not None and PickPlace(env, goal).placed()
    record = {"goal": list(goal), "placed_at": placed_at, "stays": bool(stays), "steps": len(actions),
              "others_moved_m": moved, "passed": bool(stays and max(moved.values()) <= 0.02)}
    return record, np.stack(actions), np.stack(states)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replan-steps", type=int, default=e7.PROTOCOL["replan_steps"])
    parser.add_argument("--wait-steps", type=int, default=e7.PROTOCOL["num_steps_wait"],
                        help="warm-up steps of the model the script is for")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--rim-grasp", choices=RIM_GRASPS, default="beside")
    parser.add_argument("--rollouts", type=Path,
                        help="a model's rollouts of these seeds (seed<seed>_<variant>_0.npz), for the moka pot tasks")
    args = parser.parse_args()
    runs = args.output_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    records = []
    for variant in args.task_ids:
        task = suite.get_task(variant)
        seed = _episode_seed(args.seed, variant, 0)
        after = scripted_after(task.name)
        for arm in ("correct", "wrong") if scripted_objects(task.name)[1] else ("correct",):
            # the runner's episode: environment, seed, reset and warm-up
            env = create_libero_environment(task, e7.PROTOCOL["camera_resolution"], seed)
            env.seed(seed)
            env.reset()
            env.set_init_state(initial_states_for_variant(suite, variant)[0])
            for _ in range(args.wait_steps):
                env.step(LIBERO_DUMMY_ACTION)
            start = None
            if after is not None:
                policy = np.load(args.rollouts / f"seed{args.seed}_{variant}_0.npz")["states"]
                start = first_after(env, policy, after)
                env.set_init_state(policy[start])
            record, actions, states = check(env, scripted_goal(env, task.name, arm == "wrong"),
                                            args.replan_steps, args.max_steps, args.rim_grasp)
            env.close()
            np.savez_compressed(runs / f"seed{args.seed}_{variant}_{arm}.npz", actions=actions, states=states)
            records.append({"variant": variant, "seed": args.seed, "arm": arm, "task": task.name,
                            "rim_grasp": args.rim_grasp, "start_step": start, **record})
            print(f"{variant} {arm} placed_at {record['placed_at']} passed {record['passed']}", flush=True)
    (args.output_dir / f"check_seed{args.seed}.json").write_text(json.dumps(records, indent=1))
    passed = sum(record["passed"] for record in records)
    print(f"RESULT script check seed {args.seed} {passed}/{len(records)}", flush=True)


if __name__ == "__main__":
    main()
