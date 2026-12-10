"""Smoke check of the beside-the-handle grasp: seed 59, variants 264 and 1666 under the correct future (in no
analysis).

Every call up to the subgoal must carry a replaced future, and none after the first call without one. At 264's
first call the state and seed are those of the pilot's smoke under its grasp opposite the handle, so the model
generates the same future, and the two replacements must differ, since they show different grasps. Prints each
episode's outcome from outcomes.json.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT_SMOKE = HERE.parent / "fastwam_e7_arm_b/smoke/ood/correct"


def trials(folder):
    out = {}
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        if not report.get("completed"):
            raise SystemExit(f"{path} did not complete")
        out.update({t["task_id"]: t for t in report["trials"]})
    return out


def main():
    beside, opposite = trials(HERE / "smoke/ood/correct"), trials(PILOT_SMOKE)
    outcomes = {row["variant"]: row for row in json.loads((HERE / "smoke/outcomes.json").read_text())}
    ok = set(beside) == {264, 1666}
    for variant in sorted(beside):
        calls = [call["scripted"] for call in beside[variant]["inference_metadata"]]
        replaced = [call for call in calls if call["replaced"]]
        ok = ok and calls[0]["replaced"] and all(not call["replaced"] for call in calls[len(replaced):])
        row = outcomes[variant]
        print(variant, "success", beside[variant]["success"], "steps", beside[variant]["policy_steps"],
              "replaced calls", len(replaced), "of", len(calls), "subgoal step", row["subgoal_step"],
              "first held", row["first_held"], "first call future diff", round(calls[0]["future_abs_diff"], 4))
    first = [arm[264]["inference_metadata"][0]["scripted"] for arm in (beside, opposite)]
    differ = first[0]["future_abs_diff"] != first[1]["future_abs_diff"]
    print("264 first-call replacement differs from the pilot's:", differ)
    ok = ok and differ
    print("SMOKE OK" if ok else "SMOKE FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
