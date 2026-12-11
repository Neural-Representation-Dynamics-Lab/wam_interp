"""Smoke check of the moka pot window: seed 59, variants 15 and 1871 under the correct future (in no analysis).

In each episode the calls must be waiting until the task's first step holds, then replaced until moka_pot_1 is
on the stove and let go, then neither, with at least one replaced call. The first replaced call must be the
first call at or after the step the first step first holds (outcomes.json), and the calls after the window must
come at or after the let-go step. Prints each episode's outcome.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXECUTED = 10


def trials(folder):
    out = {}
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        if not report.get("completed"):
            raise SystemExit(f"{path} did not complete")
        out.update({t["task_id"]: t for t in report["trials"]})
    return out


def phases(calls):
    """Lengths of the waiting, replaced and after parts, or None if the calls are not in that order."""
    kinds = ["waiting" if c.get("waiting") else "replaced" if c["replaced"] else "after" for c in calls]
    counts = [kinds.count(kind) for kind in ("waiting", "replaced", "after")]
    expected = ["waiting"] * counts[0] + ["replaced"] * counts[1] + ["after"] * counts[2]
    return counts if kinds == expected else None


def main():
    episodes = trials(HERE / "smoke/ood/correct")
    outcomes = {row["variant"]: row for row in json.loads((HERE / "smoke/outcomes.json").read_text())}
    ok = set(episodes) == {15, 1871}
    for variant, t in sorted(episodes.items()):
        calls = [call["scripted"] for call in t["inference_metadata"]]
        row = outcomes[variant]
        counts = phases(calls)
        good = counts is not None and counts[1] > 0 and row["first_step"] is not None
        if good:
            at = [t["warmup_steps"] + EXECUTED * i for i in range(len(calls))]
            first, after = counts[0], counts[0] + counts[1]
            good = at[first] >= row["first_step"] and (first == 0 or at[first - 1] < row["first_step"])
            if after < len(calls):
                good = good and row["let_go_step"] is not None and at[after] >= row["let_go_step"] > at[after - 1]
        print(variant, "success", t["success"], "steps", t["warmup_steps"] + t["policy_steps"],
              "calls waiting/replaced/after", counts, "first step", row["first_step"], "subgoal", row["subgoal_step"],
              "let go", row["let_go_step"], "pinch", row["pinch_step"], "on handle", row["pinch_on_handle"],
              "max anchor error", max((c["anchor_error"] for c in calls if c["replaced"]), default=None),
              "ok" if good else "NOT OK")
        ok = ok and good
    print("SMOKE OK" if ok else "SMOKE FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
