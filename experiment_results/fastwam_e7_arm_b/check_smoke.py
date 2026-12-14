"""Smoke check of the scripted runner: seed 59, variants 264 and 1553 under correct and wrong (in no analysis).

Every call up to the subgoal must carry a replaced future, and at an episode's first call, where both arms
generate the same future from the same state and seed, the two replacements must differ, since they show
different objects. Prints each episode's outcome from outcomes.json.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def trials(arm):
    out = {}
    for path in sorted((HERE / "smoke/ood" / arm).glob("*.json")):
        report = json.loads(path.read_text())
        if not report.get("completed"):
            raise SystemExit(f"{path} did not complete")
        out.update({t["task_id"]: t for t in report["trials"]})
    return out


def main():
    correct, wrong = trials("correct"), trials("wrong")
    outcomes = {(row["arm"], row["variant"]): row for row in json.loads((HERE / "smoke/outcomes.json").read_text())}
    ok = set(correct) == set(wrong) == {264, 1553}
    for variant in sorted(correct):
        first = [arm[variant]["inference_metadata"][0]["scripted"] for arm in (correct, wrong)]
        differ = first[0]["future_abs_diff"] != first[1]["future_abs_diff"]
        ok = ok and differ and all(call["replaced"] for call in first)
        for name, arm in (("correct", correct), ("wrong", wrong)):
            calls = [call["scripted"] for call in arm[variant]["inference_metadata"]]
            replaced = [call for call in calls if call["replaced"]]
            row = outcomes[(name, variant)]
            # after the first call without a replacement none follows
            ok = ok and all(not call["replaced"] for call in calls[len(replaced):])
            print(variant, name, "success", arm[variant]["success"], "steps", arm[variant]["policy_steps"],
                  "replaced calls", len(replaced), "of", len(calls), "subgoal step", row["subgoal_step"],
                  "wrong object step", row["wrong_step"], "first held", row["first_held"],
                  "first call future diff", round(first[name == "wrong"]["future_abs_diff"], 4))
        print(variant, "first-call replacements differ:", differ)
    print("SMOKE OK" if ok else "SMOKE FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
