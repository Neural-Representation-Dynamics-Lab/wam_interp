"""Descriptive, not part of the fixed analysis: the closed-loop episodes next to the open-loop ones.

- The first call of a closed-loop episode starts from the state and seed of the open-loop episode, so the executed
  replacement's record there must equal the open-loop record.
- Successes by task (ID) and factor (OOD) under native, roundtrip and render, and the episodes whose outcome
  differs from native.
- How far the executed replacement moves the action from the native chunk of the same call, per episode as the
  median over its calls and over its first FIRST calls, closed loop against open loop by exact sign-flip.
- Policy steps on the episodes that succeed under both native and the replacement.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from analyze_longwam import CLIPS, RUNS, against, calls, ours  # noqa: E402

FIRST = 10
SAME_AT_FIRST_CALL = ("action_abs_diff", "future_abs_diff", "video_abs_diff", "frames_vs_native", "reconstruction")


def deviation(trial, name, first=None):
    return statistics.median(r["action_abs_diff"]["executed"] for r in calls(trial, name)[:first])


def main():
    out = {}
    for arm in ("id", "ood"):
        native = ours(RUNS / arm / "native", arm)
        runs = {"native": native, **{name: ours(RUNS / arm / name, arm) for name in CLIPS}}
        keys = sorted(native)
        group = (lambda k: k[0]) if arm == "id" else (lambda k: native[k]["category"])
        successes = defaultdict(lambda: defaultdict(int))
        for k in keys:
            successes[str(group(k))]["episodes"] += 1
            for name, episodes in runs.items():
                successes[str(group(k))][name] += episodes[k]["success"]
        row = {"successes": successes}
        for name in CLIPS:
            closed = runs[name]
            first = sum(all(calls(closed[k], name)[0][f] == calls(native[k], name)[0][f] for f in SAME_AT_FIRST_CALL)
                        for k in keys)
            both = [k for k in keys if native[k]["success"] and closed[k]["success"]]
            steps = {run: {k: episodes[k]["policy_steps"] for k in both} for run, episodes in (("closed", closed), ("native", native))}
            row[name] = {
                "first_call_equal_to_open_loop": f"{first} of {len(keys)}",
                "fails_where_native_succeeds": [list(k) for k in keys if native[k]["success"] and not closed[k]["success"]],
                "succeeds_where_native_fails": [list(k) for k in keys if closed[k]["success"] and not native[k]["success"]],
                "steps_where_both_succeed": {"episodes": len(both),
                                             "native": statistics.median(steps["native"].values()),
                                             "closed": statistics.median(steps["closed"].values()),
                                             "closed_minus_native": against(steps["closed"], steps["native"], both)},
            }
            for label, limit in (("all_calls", None), (f"first_{FIRST}_calls", FIRST)):
                a = {k: deviation(closed[k], name, limit) for k in keys}
                b = {k: deviation(native[k], name, limit) for k in keys}
                row[name][label] = {"closed": statistics.median(a.values()), "open": statistics.median(b.values()),
                                    "closed_minus_open": against(a, b, keys)}
        out[arm] = row
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
