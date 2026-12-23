"""Check that recording leaves the episodes as they were, before the runs.

The record step on OOD variants 58 and 10 (seed 42) and on the first state of each ID task (seed 43) must equal
the saved normal rollouts bitwise (actions and simulator states) and in their outcome fields, with every call on
the IDM path and carrying a first_frame change of 10 steps x 7. Needs numpy.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPLORE = HERE.parent
FIELDS = ("success", "policy_steps", "inference_calls", "termination_reason", "seed", "initial_state_index")
# folder under check/, the earlier normal run, its seed, episodes expected
PAIRS = (("ood/record", EXPLORE / "e7_fastwam/seeds/ood/normal", 42, 2),
         ("id/record", EXPLORE / "e7_firstframe_id/runs/id/normal", 43, 10))


def trials(folder):
    out = {}
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        if not report.get("completed"):
            raise SystemExit(f"{path} did not complete")
        for t in report["trials"]:
            out[report["config"]["seed"], t["task_id"], t["trial_index"]] = t
    return out


def main():
    same = True
    for name, earlier_dir, seed, expected in PAIRS:
        new_dir = HERE / "check" / name
        new, earlier = trials(new_dir), trials(earlier_dir)
        if len(new) != expected or any(key[0] != seed for key in new):
            print(name, "has", len(new), "episodes, expected", expected, "on seed", seed)
            same = False
        for key, t in sorted(new.items()):
            differs = [f for f in FIELDS if t[f] != earlier[key][f]]
            if any(call["condition"] != "idm" for call in t["inference_metadata"]):
                differs.append("condition")
            if any(np.shape(call["first_frame_change"]) != (10, 7) for call in t["inference_metadata"]):
                differs.append("change shape")
            file = "rollouts/seed{}_{}_{}.npz".format(*key)
            a, b = np.load(new_dir / file), np.load(earlier_dir / file)
            differs += [k for k in ("actions", "states") if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
            print(name, *key, "success", t["success"], "steps", t["policy_steps"], "differs:", differs or "nothing")
            same = same and not differs
    print("ALL EQUAL" if same else "DIFFERENT")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
