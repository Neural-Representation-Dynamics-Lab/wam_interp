"""The arm or the objects: which of the two does the policy need in its future? Full episodes as in the stage "success": at
every call the policy acts on a render of its own plan. Here a whole part of that render is missing or stands still.

  no_arm           the arm is left out
  no_objects       every object and fixture is left out
  arm_frozen       the arm stays where it is now, the objects move as planned; the wrist camera stands still with the arm
  objects_frozen   the objects stay where they are now, the arm moves as planned
  all_frozen       nothing moves: a still picture

OpenWAM did not take part in the stage "success", so it also gets unedited, arm (drifts 3 cm) and table (tinted) here.

    python -m e1e3.parts --model fastwam
"""
import argparse
import os
import time

from .closedloop import SETTINGS, episode, small
from .common import WORK, protocol, work_through, write_json, write_npz
from .models import load
from .scenes import tasks_of
from .success import PlanFuture, open_episode, options, variants

EDITS = {"no_arm": {"hide": "arm"}, "no_objects": {"hide": "objects"}, "arm_frozen": {"freeze": "arm"},
         "objects_frozen": {"freeze": "objects"}, "all_frozen": {"freeze": "all"}}
MISSING, FROZEN = ("no_arm", "no_objects"), ("arm_frozen", "objects_frozen", "all_frozen")


class PartsFuture(PlanFuture):
    """A render of the policy's own plan in which a part is left out or stands still. What is left out is missing from the
    clip's first frame on. What stands still does so from the moment the policy looks at, so the first frame is the real one."""

    def __init__(self, hide=None, freeze=None, **more):
        super().__init__(look={"hide": hide} if hide else {}, **more)
        self.freeze = freeze

    def clip(self, policy, scene, commands, zero, seed, look, offset):
        if self.freeze and look is self.look:  # not for the plain clip that the edit is measured against
            look = {"freeze": (self.freeze, scene.drawn)}
        scene.remember = False  # the frames of a plan are not what the policy sees now
        try:
            return super().clip(policy, scene, commands, zero, seed, look, offset)
        finally:
            scene.remember = True


# --- which episodes ---------------------------------------------------------------------------------------------------
def episodes_of(proto, model):
    """[(name, condition, episode)]: all conditions of an episode close together. LIBERO-10 first."""
    plan, rows = proto["more"]["parts"], proto["full"]["success_episodes"]
    rows = rows["fastwam"] if model == "openwam" else rows[model][:plan["lingbot_va_episodes"]] if model == "lingbot_va" else \
        rows[model]
    normal, changed = [r for r in rows if "variant" not in r], [r for r in rows if "variant" in r]
    out, still = [], set(plan["frozen_states"][model])
    for row in normal:
        more = (*plan["extra"].get(model, ()), *MISSING, *(FROZEN if row["trial"] in still else ()))
        out += [(f"{condition}/{row['name']}", condition, row) for condition in more]
    if model == "fastwam":
        out += [(f"{condition}/{row['name']}", condition, row) for row in changed for condition in MISSING]
    return out


def future_of(proto, scene, condition, row, model):
    """What replaces the policy's own future, or a text: why this condition does not apply to this scene."""
    rules = {"ramp": proto["reach"]["controller"]["ramp_steps"], "replan": SETTINGS[model]["replan"]}
    if condition in EDITS:
        return PartsFuture(**EDITS[condition], measure=True, **rules)
    choice = options(proto, scene, condition, row, model)  # unedited, arm, table: as in the stage "success"
    if isinstance(choice, str):
        return choice
    _, look, offset = choice
    return PlanFuture(look=look, offset=offset, measure=condition != "unedited", **rules)


def run_episode(policy, proto, tasks, plus, name, condition, row, folder, limit=None):
    began = time.perf_counter()
    scene, seed = open_episode(proto, tasks, plus, row, policy.name)
    try:
        future = future_of(proto, scene, condition, row, policy.name)
        if isinstance(future, str):
            write_json(folder / f"{name}.json", {"model": policy.name, "condition": condition, "episode": row, "skipped": future})
            return
        scene.remember = isinstance(future, PartsFuture)
        summary, arrays = episode(policy, scene, scene.warm, seed, future=future, limit=limit,
                                  quiet=proto["more"]["parts"]["quiet"])
        summary.update({"model": policy.name, "condition": condition, "episode": row,
                        "drift_m": None if future.offset is None else future.offset.tolist(),
                        "total_seconds": time.perf_counter() - began})
        write_npz(folder / f"{name}.npz", small(arrays))
        write_json(folder / f"{name}.json", summary)
        print(f"{policy.name} {name}: {'solved' if summary['success'] else 'not solved'} in {summary['steps']} steps"
              f"{', stood still' if summary.get('stood_still') else ''}, {summary['total_seconds']:.0f} s", flush=True)
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-steps", type=int, default=40 if os.environ.get("E1E3_TINY") else None)
    args = parser.parse_args()
    proto, folder = protocol(), WORK / "results" / "parts" / args.model
    units = [(name, (condition, row)) for name, condition, row in episodes_of(proto, args.model)]
    if all((folder / f"{n}.json").exists() for n, _ in units):
        print("nothing left to do")
        return
    tasks, plus = tasks_of(proto), variants(proto) if any("variant" in row for _, (_, row) in units) else {}
    policy = load(args.model, WORK / "weights")
    failed = work_through(units, lambda n: folder / f"{n}.json", lambda n, unit: run_episode(
        policy, proto, tasks, plus, n, *unit, folder, args.max_steps))
    if failed:
        raise SystemExit(f"{len(failed)} episodes failed: {failed[:20]}")


if __name__ == "__main__":
    main()
