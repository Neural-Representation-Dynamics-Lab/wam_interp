"""Finds the starts the tests can use, before any model runs: the target can really be moved, all four scripted reaches
work, and the move can be seen. Also notes which smaller and larger moves work, the distractor, and whether the mug can
be turned. The results are frozen in starts.json. We ran this once; the package does not run it.

    python -m e1e3.survey --tasks 0 1 --out survey
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .common import protocol, write_json
from .scenes import Edits, object_check, tasks_of
from .sim import Scene


def survey(proto, tasks, task_id, state):
    scene = Scene(tasks[task_id][0], tasks[task_id][1][state], warmup=proto["warmup_steps"])
    try:
        edits = Edits(proto, scene, task_id, state)
        out = {"task": task_id, "state": state, "usable": False}
        runs = edits.move_target()
        if runs is None:
            return {**out, "why": "target cannot be moved or a reach fails", "problems": edits.report["problems"]}
        ends = {key: run["eef"][-1] for key, run in runs.items()}
        shift = 100 * float(np.linalg.norm((ends["T1A1"] - ends["T0A0"])[:2]))
        low, high = (100 * x for x in proto["limits"]["moved_target_m"])
        out.update(sign=edits.sign, flipped=edits.report["target"]["flipped"], end_shift_cm=shift)
        out["seen"] = object_check(scene, edits.bases["plain"], edits.bases["target"], edits.target)
        out["doses"] = {}
        for dose in (0.5, 1.5):
            base, _ = edits.moved(edits.target, dose * edits.offset)
            ok = base is not None
            if ok:
                goal = edits.goal0 + np.r_[dose * edits.offset, 0.0]
                edits.bases["dose"] = base
                ok = edits.reach("dose", goal)[2] and edits.reach("plain", goal)[2]
            out["doses"][str(dose)] = bool(ok)
        found = edits.move_distractor(runs["T0A0"]["eef"])
        if found is not None:
            out["distractor"] = {k: found[k] for k in ("object", "clearance_m", "visible", "offset_m")}
            out["distractor"]["reach_ok"] = edits.reach("distractor", edits.goal0)[2]
            out["distractor"]["seen"] = object_check(scene, edits.bases["plain"], edits.bases["distractor"],
                                                     found["object"])["agentview"]["changed"]
        if "mug" in edits.target:
            base, report = edits.moved(edits.target, np.zeros(2), np.pi)
            out["mug_turns"] = base is not None
        seen = out["seen"]["agentview"]["changed"]
        problems = list(edits.report["problems"])
        if not low <= shift <= high:
            problems.append(f"the arm's end point moves {shift:.1f} cm")
        if seen < proto["visibility"]["changed_pixels"]:
            problems.append(f"the move changes only {100 * seen:.2f}% of the pixels")
        out.update(problems=problems, usable=not problems)
        return out
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, nargs="+", required=True)
    parser.add_argument("--states", type=int, nargs=2, default=[0, 50])
    parser.add_argument("--want", type=int, default=20, help="usable states from 5 on per task")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    proto = protocol()
    tasks = tasks_of(proto)
    for task_id in args.tasks:
        good = 0
        for state in range(*args.states):
            path = args.out / f"t{task_id}_s{state}.json"
            row = json.loads(path.read_text()) if path.exists() else survey(proto, tasks, task_id, state)
            write_json(path, row)
            good += row["usable"] and state >= 5
            print(task_id, state, row["usable"], row.get("why") or row["problems"], good, flush=True)
            if good >= args.want:
                break


if __name__ == "__main__":
    main()
