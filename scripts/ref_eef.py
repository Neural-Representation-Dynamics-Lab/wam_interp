"""How far E7's scripted runs have moved at each control step (tasks/corr2.md "REF1"): no model, physics only.

Per E7 ID start, both scripted approaches are rendered as E7 renders them; the end-effector shift along the pair
axis (object A -> object B, tabletop) is recorded at control steps 0-32. The slowed clips show the run at an earlier
step than the normal clip ends on: LB1's "_slow" ends on step 6 of a 12-step clip, SEM1's on step 16 of a 32-step
clip. shown = sep(early) / sep(late), with sep(t) = shift_B(t) - shift_A(t), is the share of the normal clip's
separation that the slowed clip shows.

    python scripts/ref_eef.py --output-dir results/ref1   -> OUT/rows.json, summary on stdout
"""

import argparse
import json
from pathlib import Path

import numpy as np

PAIRS = {"lb1": (6, 12), "sem1": (16, 32)}  # (step the slowed clip ends on, step the normal clip ends on)
CAMERA_RESOLUTION = 128  # rendering only; the physics does not depend on it


def axis_shifts(eef, axis):
    """[T, 3] end-effector positions, tabletop unit axis -> [T] shift along the axis from step 0 (m)."""
    return (eef[:, :2] - eef[0, :2]) @ axis


def shown(shift, early, late):
    """{label: [T] shift} for the pair (A, B) in order -> sep(early) / sep(late)."""
    a, b = shift.values()
    return float((b[early] - a[early]) / (b[late] - a[late]))


def main():
    import e7_scripted_future as E7

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, default=Path("configs/experiments/e7_scripted_future.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    protocol["pilot"]["camera_resolution"] = CAMERA_RESOLUTION
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for start in E7.id_starts(protocol["id_states"]):
        labels = list(protocol["pairs"][str(start["base_task"])])
        row = {key: start[key] for key in ("unit", "base_task", "task_id")} | {"labels": labels, "approach": {}}
        references = E7.scripted_references(protocol, start, row)
        if references is not None:
            _, axis = E7.object_axis(references[labels[0]], labels)
            shift = {lab: axis_shifts(references[lab].arrays["eef_position"], axis) for lab in labels}
            row["shift_m"] = {lab: s.tolist() for lab, s in shift.items()}
            row["shown"] = {name: shown(shift, *steps) for name, steps in PAIRS.items()}
        rows.append(row)
        (args.output_dir / "rows.json").write_text(json.dumps({"pairs": PAIRS, "completed": False, "rows": rows}))
        print(json.dumps({k: row[k] for k in ("unit", "rejected", "shown") if k in row}), flush=True)
    (args.output_dir / "rows.json").write_text(json.dumps({"pairs": PAIRS, "completed": True, "rows": rows}))
    used = [r for r in rows if "shown" in r]
    print("RESULT", json.dumps({"used": len(used), **{n: {"mean": float(np.mean([r["shown"][n] for r in used])),
                                                        "min": float(np.min([r["shown"][n] for r in used])),
                                                        "max": float(np.max([r["shown"][n] for r in used]))}
                                                    for n in PAIRS}}), flush=True)


if __name__ == "__main__":
    main()
