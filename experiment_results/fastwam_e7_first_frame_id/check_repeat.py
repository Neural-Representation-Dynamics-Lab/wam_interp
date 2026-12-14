"""Check that the code repeats the earlier seed 42 episodes before the new seeds run.

OOD idm (variants 58 and 10) and ID first_frame (first state of each task) must equal the saved rollouts bitwise
(actions and simulator states) and in their outcome fields. The 11-26 ID idm run saved no rollouts, so the first
state of each task is compared on outcome fields only. Needs numpy.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPLORE = HERE.parent
FIELDS = ("success", "policy_steps", "inference_calls", "termination_reason", "seed", "initial_state_index")
# folder under check/, the earlier run, the condition, episodes expected, whether the earlier run saved rollouts
PAIRS = (("ood/normal", EXPLORE / "e7_fastwam/seeds/ood/normal", "idm", 2, True),
         ("id/first_frame", EXPLORE / "e7_firstframe/runs/id/first_frame", "first_frame", 10, True),
         ("id/normal", EXPLORE / "e7_fastwam/id/normal", "idm", 10, False))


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
    for name, earlier_dir, condition, expected, rollouts in PAIRS:
        new_dir = HERE / "check" / name
        new, earlier = trials(new_dir), trials(earlier_dir)
        if len(new) != expected:
            print(name, "has", len(new), "episodes, expected", expected)
            same = False
        for key, t in sorted(new.items()):
            differs = [f for f in FIELDS if t[f] != earlier[key][f]]
            if any(call["condition"] != condition for call in t["inference_metadata"]):
                differs.append("condition")
            if rollouts:
                file = "rollouts/seed{}_{}_{}.npz".format(*key)
                a, b = np.load(new_dir / file), np.load(earlier_dir / file)
                differs += [k for k in ("actions", "states") if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
            print(name, *key, "success", t["success"], "steps", t["policy_steps"],
                  "bitwise" if rollouts else "outcome fields only", "differs:", differs or "nothing")
            same = same and not differs
    print("ALL EQUAL" if same else "DIFFERENT")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
