"""How Fast-WAM grasps the white mug in its successful normal rollouts of tasks 4 and 6 (seeds 42 to 51), in the
mug's own frame, against the script's rim grasp. Design probe for the mug grasp rerun, no policy outcome used.

At the first step the mug is grasped between the pads (first_place.json), and at its first placement:
- where the grip site is on the rim: the angle from the handle, the distance from the wall's centre line, the
  depth below the top;
- the closing direction against the radial direction at that point;
- the tilt of the fingers from straight down, and the direction they lean, against the radial direction;
- the approach: where the grip site was 10 and 20 steps before the grasp.
"""
import json
from pathlib import Path

import numpy as np
import wam_interp.evaluations.LIBERO.runner as libero_runner
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment

import e7_pick_place as pp

ROOT = Path("/home/infidea/jiwon-file/research/NRDL/wam-proj/explore/e7_fastwam")
HERE = Path(__file__).resolve().parent
MUG = "porcelain_mug_1"


def signed(a, b):
    """Angle from horizontal vector a to b, counterclockwise seen from above, in degrees."""
    return float(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))


def mug_frame(script):
    """Wall centre, radius, top and handle direction, as the script's rim grasp computes them."""
    position, matrix = script.pose(MUG)
    geoms = script.geoms[MUG]
    centres = np.array([(script.data.geom_xpos[g] - position) @ matrix for g in geoms])
    tops = np.array([script.box(g)[:, 2].max() for g in geoms])
    top = script.corners(MUG)[:, 2].max()
    wall = tops > top - 0.004
    axis = centres[wall, :2].mean(0)
    radius = np.linalg.norm(centres[wall, :2] - axis, axis=1).mean()
    outside = np.linalg.norm(centres[:, :2] - axis, axis=1) > radius + 0.008
    handle = pp.horizontal(matrix @ np.r_[centres[outside, :2].mean(0) - axis, 0.0])
    centre = position + matrix @ np.r_[axis, 0.0]
    return centre, radius, top, handle, matrix


def grip(script):
    site = script.robot.eef_site_id
    return script.data.site_xpos[site].copy(), script.data.site_xmat[site].reshape(3, 3).copy()


def describe(script):
    centre, radius, top, handle, matrix = mug_frame(script)
    eef, frame = grip(script)
    radial = pp.horizontal(eef - centre)
    closing = pp.horizontal(frame[:, 0])
    pointing = frame[:, 2]  # the fingers point along this axis; straight down is (0, 0, -1)
    tilt = float(np.degrees(np.arccos(np.clip(-pointing[2], -1, 1))))
    lean = pp.horizontal(pointing) if tilt > 0.5 else None
    return {
        "from_handle_deg": signed(handle, radial),
        "off_wall_m": float(np.linalg.norm((eef - centre)[:2]) - radius),
        "below_top_m": float(top - eef[2]),
        "closing_vs_radial_deg": float(np.degrees(np.arccos(min(1.0, abs(closing @ radial))))),
        "tilt_deg": tilt,
        "lean_vs_radial_deg": None if lean is None else signed(radial, lean),
        "lean_vs_closing_deg": None if lean is None else signed(closing, lean),
        "mug_upright_deg": float(np.degrees(np.arccos(np.clip(matrix[2, 2], -1, 1)))),
        "radius_m": float(radius),
        "opening_m": float(script.opening()),
        "pads_touch": pads_touch(script, radius),
    }


def pads_touch(script, radius):
    """Which part of the mug the finger pads touch: its wall, its handle, or both."""
    position, matrix = script.pose(MUG)
    geoms = script.geoms[MUG]
    centres = np.array([(script.data.geom_xpos[g] - position) @ matrix for g in geoms])
    tops = np.array([script.box(g)[:, 2].max() for g in geoms])
    axis = centres[tops > script.corners(MUG)[:, 2].max() - 0.004, :2].mean(0)
    handle = {g for g, c in zip(geoms, centres) if np.linalg.norm(c[:2] - axis) > radius + 0.008}
    gripper = script.robot.gripper
    pads = {script.env.sim.model.geom_name2id(name) for side in ("left_fingerpad", "right_fingerpad")
            for name in gripper.important_geoms[side]}
    parts = set()
    for contact in script.data.contact:
        pair = {contact.geom1, contact.geom2}
        if pair & pads and pair & set(geoms):
            parts.add("handle" if pair & handle else "wall")
    return "+".join(sorted(parts)) or "none"


def main():
    rows = [r for r in json.load(open(HERE / "first_place.json")) if r["base"] in (4, 6)]
    suite = libero_runner._get_suite("libero_10")
    out = []
    for r in rows:
        name, t = r["first_grasp"]
        if name != MUG:
            out.append({"variant": r["variant"], "seed": r["seed"], "first_grasp": name})
            continue
        path = next(p for p in (ROOT / d / "ood/normal/rollouts" / f"seed{r['seed']}_{r['variant']}_0.npz"
                                for d in ("seeds", "eval")) if p.exists())
        states = np.load(path)["states"]
        task = suite.get_task(r["variant"])
        env = create_libero_environment(task, 128, _episode_seed(r["seed"], r["variant"], 0))
        env.seed(_episode_seed(r["seed"], r["variant"], 0))
        env.reset()
        script = pp.PickPlace(env, pp.scripted_goal(env, task.name))
        sim = env.env.sim

        def at(i):
            sim.set_state_from_flattened(states[i])
            sim.forward()

        at(t)
        record = {"base": r["base"], "variant": r["variant"], "seed": r["seed"], "category": r["category"],
                  "grasp_step": t, "grasp": describe(script)}
        centre, _, _, _, _ = mug_frame(script)
        point, _ = grip(script)
        approach = {}
        for back in (10, 20):
            at(max(t - back, 0))
            eef, _ = grip(script)
            approach[f"{back}_before"] = {"above_m": float(eef[2] - point[2]),
                                          "aside_m": float(np.linalg.norm((eef - point)[:2])),
                                          "outward_m": float((eef - point)[:2] @ pp.horizontal(point - centre)[:2])}
        record["approach"] = approach
        placed = r["first_true"].get(MUG)
        if placed is not None:
            at(placed)
            record["placed_step"] = placed
            record["placed"] = describe(script)
        out.append(record)
        env.close()
        g = record["grasp"]
        print(r["base"], r["variant"], r["seed"], t, {k: round(v, 3) if isinstance(v, float) else v
                                                     for k, v in g.items()}, flush=True)
    json.dump(out, open(HERE / "policy_mug_grasp.json", "w"), indent=1)


if __name__ == "__main__":
    main()
