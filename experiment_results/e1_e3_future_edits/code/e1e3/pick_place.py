"""Jiwon's scripted pick and place (scripts/e7_pick_place.py of the repository, branch feat/e7-mug-grasp-arms at
1758e1a): the class and its constants, unchanged. Only its command line and task tables are left out.

It takes every decision from the current simulator state. Mugs are wider than the gripper, so it grasps them by the rim,
at the side and depth of one of RIM_GRASPS."""
import mujoco
import numpy as np

POSITION_SCALE, ROTATION_SCALE = 0.05, 0.5  # metres and radians per unit of the OSC_POSE action
# Fast-WAM's own actions in its successful rollouts of these tasks: 90th and 99th percentile.
POSITION_CAP, ROTATION_CAP = 0.75, 0.1
OPEN, CLOSE = -1.0, 1.0
MAX_WIDTH = 0.07  # widest body grasped across; the fingers open to 7.8 cm
FINGERTIP = 0.012  # the fingers reach this far below the grip site
HAND_BOTTOM, HAND_LENGTH, HAND_WIDTH = 0.026, 0.105, 0.035  # the hand above the grip site, and its half sizes
PAD_DEPTH = 0.03  # grip site below the object's top in a body grasp
# Rim grasps: degrees counterclockwise from the handle seen from above, and metres below the top. beside_deep is where
# Fast-WAM grasps the white mug by its wall (101 of its 150 successful grasps, most others take the handle), the
# median of both. Opposite the handle and 1.8 cm deep is the grasp of the first arm B runs.
RIM_GRASPS = {"beside_deep": (36.0, 0.031), "beside_shallow": (36.0, 0.018), "opposite_deep": (180.0, 0.031),
              "opposite_shallow": (180.0, 0.018), "mirror_deep": (-36.0, 0.031)}
# Fast-WAM grasps the moka pot at the root of its handle (a pad on the handle in 90 of its 124 grasps in successful
# rollouts of tasks 2 and 8): the grip site a median 4.6 cm toward the handle and 4.2 cm above the pot's centre,
# in the pot's frame, the fingers closing across the handle.
HANDLE_GRIP = {"moka_pot": np.array([0.0, 0.046, 0.042])}
# Where Fast-WAM puts the second moka pot on the stove, from the centre of the cook region (median of 41).
SECOND_SPOT = np.array([0.05, 0.04])
CLEARANCE, RELEASE = 0.03, 0.01  # above the other objects while moving, above the region when letting go
XY_TOLERANCE, Z_TOLERANCE, YAW_TOLERANCE = 0.008, 0.006, 0.1

SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def capped(vector, cap):
    largest = np.abs(vector).max()
    return vector if largest <= cap else vector * (cap / largest)


def horizontal(vector):
    flat = np.array([vector[0], vector[1], 0.0])
    return flat / np.linalg.norm(flat)


class PickPlace:
    def __init__(self, env, goal, rim_grasp="beside_deep"):
        self.env, self.goal, self.obj = env.env, tuple(goal), goal[1]
        self.rim_grasp = RIM_GRASPS[rim_grasp]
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

    def lifted(self, name):
        """On the gripper and resting on nothing."""
        hand, other = self.touches(name)
        return hand and not other

    def carried(self, name):
        """Comes along with the hand: grasped between the pads, or caught on the gripper and resting on nothing
        (Fast-WAM leaves mugs jammed between its open fingers)."""
        return self.holding(name) or self.lifted(name)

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
        whether the hand may come down beside it and slide in, which a rim or handle grasp may not."""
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
        """A point on the wall of an upright cup, at the rim grasp's angle from the handle and depth, with the
        fingers closing across the wall. The wall is the geoms that reach the top, the handle those outside it;
        without a handle the fingers close across the wall along their current direction."""
        degrees, depth = self.rim_grasp
        centres = np.array([(self.data.geom_xpos[geom] - position) @ matrix for geom in self.geoms[self.obj]])
        tops = np.array([self.box(geom)[:, 2].max() for geom in self.geoms[self.obj]])
        wall = tops > top - 0.004
        axis = centres[wall, :2].mean(0)
        radius = np.linalg.norm(centres[wall, :2] - axis, axis=1).mean()
        outside = np.linalg.norm(centres[:, :2] - axis, axis=1) > radius + 0.008
        if outside.any():
            handle = horizontal(matrix @ np.r_[centres[outside, :2].mean(0) - axis, 0.0])
            cos, sin = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
            side = np.array([cos * handle[0] - sin * handle[1], sin * handle[0] + cos * handle[1], 0.0])
        else:
            side = horizontal(frame[:, 0])
        point = position + matrix @ np.r_[axis, 0.0] + radius * side
        return np.r_[point[:2], top - depth], side, False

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
