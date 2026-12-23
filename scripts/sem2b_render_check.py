"""SEM2b render checks (tasks/corr2.md): replay E7's scripted runs with the render-only edits, without the model.

  python scripts/sem2b_render_check.py OUT [--sheets 3]   -> OUT/<start>/edits.json, OUT/<start>/sheet.png, OUT/gates.json
  python scripts/sem2b_render_check.py OUT --gates-only   -> OUT/gates.json from existing edits.json (e.g. a GPU run's)
"""
import argparse
import json
from pathlib import Path

import numpy as np


def gates(folder):
    """The pre-registered render gates over every start's edits.json."""
    rows = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*/edits.json"))]
    agent = [r[lab]["agentview"] for r in rows for lab in r]
    visible = [px[0] >= 30 for r in rows for px in next(iter(r.values()))["agentview"]["object_px"].values()]
    equal = [a == c for r in rows for lab in r for cam in r[lab].values() for a, c in zip(cam["arm_px"], cam["ctrl_px"])]
    keys = ("robot_changed_outside_object", "robot_changed_outside_object_1px", "robot_restored_px",
            "robot_changed_after_restore_1px")
    robot = {k: sum(v for r in rows for lab in r for cam in r[lab].values() for v in cam[k].values()) for k in keys}
    out = {"starts": len(rows),
           "object_visible_frac": float(np.mean(visible)),
           "robot_changed_outside_object_px": int(robot["robot_changed_outside_object"]),
           "robot_changed_outside_object_1px_px": int(robot["robot_changed_outside_object_1px"]),
           "robot_restored_px": int(robot["robot_restored_px"]),
           "robot_restored_max_abs": max(x for r in rows for lab in r for cam in r[lab].values()
                                         for x in cam["robot_restored_max_abs"].values()),
           "robot_changed_after_restore_1px": int(robot["robot_changed_after_restore_1px"]),
           "arm_visible_all_agentview_frames": bool(all(min(a["arm_px"]) > 0 for a in agent)),
           "ctrl_equal_frac": float(np.mean(equal)),
           "robot_changed_max_dist_px": max((x for r in rows for lab in r for cam in r[lab].values()
                                              for x in cam["robot_changed_max_dist_px"].values())),
           "ctrl_overlap_px": int(sum(cam["ctrl_overlap"] for r in rows for lab in r for cam in r[lab].values())),
           "median_object_px_frame0": float(np.median([px[0] for r in rows for px in
                                                      next(iter(r.values()))["agentview"]["object_px"].values()])),
           "median_arm_px_agentview": float(np.median([x for a in agent for x in a["arm_px"]]))}
    out["pass"] = (out["object_visible_frac"] >= 0.9 and out["robot_changed_after_restore_1px"] == 0
                   and out["arm_visible_all_agentview_frames"] and out["ctrl_equal_frac"] >= 0.99
                   and out["ctrl_overlap_px"] == 0)
    return out


def sheet(frames, path):
    """Rows: native, each removal, arm tint, control tint (agentview | wrist); columns: control steps 0, 16, 32."""
    from PIL import Image
    variants = list(frames["agentview"])
    rows = [np.concatenate([np.concatenate([frames[c][v][s] for c in ("agentview", "wrist")], 1)
                            for s in (0, 16, 32)], 1) for v in variants]
    Image.fromarray(np.concatenate(rows, 0)).save(path)
    return variants


def main():
    import e7_scripted_future as E7
    from sem1_scripted_edits import edit_frames

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("configs/experiments/e7_scripted_future.json"))
    parser.add_argument("--sheets", type=int, default=3)
    parser.add_argument("--gates-only", action="store_true")
    parser.add_argument("--tasks", type=int, nargs="+", help="only these base tasks")
    args = parser.parse_args()
    if not args.gates_only:
        protocol = json.loads(args.protocol.read_text())
        drawn = 0
        for start in E7.id_starts(protocol["id_states"]):
            if args.tasks and start["base_task"] not in args.tasks:
                continue
            row = {"approach": {}}
            references = E7.scripted_references(protocol, start, row)
            if references is None:
                print(json.dumps({"unit": start["unit"], "rejected": row["rejected"]}), flush=True)
                continue
            folder = args.output / start["unit"]
            folder.mkdir(parents=True, exist_ok=True)
            frames, sizes = edit_frames(protocol, start, references)
            (folder / "edits.json").write_text(json.dumps(sizes))
            if drawn < args.sheets:
                label = next(iter(frames))
                print(start["unit"], "sheet rows:", sheet(frames[label], folder / "sheet.png"), flush=True)
                drawn += 1
            print(json.dumps({"unit": start["unit"], "used": True}), flush=True)
    result = gates(args.output)
    (args.output / "gates.json").write_text(json.dumps(result, indent=1))
    print("GATES", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
