"""Descriptive, not part of the fixed analysis: the closed-loop matched episodes next to the closed-loop render
episodes of the validity study, call by call.

Both runs record at every call how far the executed replacement moves the executed action from the native chunk of
that call. Per episode the median over all its calls and over its first FIRST calls (failed episodes run to the
step limit, so the full median mixes in a long tail); matched against render over episodes by exact sign-flip.
Also where the outcomes differ, by factor.
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from analyze_matched import RUNS, VALIDITY, against, calls, ours, trials  # noqa: E402

FIRST = 10


def deviation(trial, name, first=None):
    return statistics.median(r["action_abs_diff"]["executed"] for r in calls(trial, name)[:first])


def main():
    out = {}
    for arm in ("id", "ood"):
        matched, render = ours(RUNS / arm / "matched", arm), trials(VALIDITY / "runs" / arm / "render", arm)
        keys = sorted(matched)
        row = {"episodes": len(keys)}
        for label, first in (("all_calls", None), (f"first_{FIRST}_calls", FIRST)):
            a = {k: deviation(matched[k], "matched", first) for k in keys}
            b = {k: deviation(render[k], "render", first) for k in keys}
            row[label] = {"matched": statistics.median(a.values()), "render": statistics.median(b.values()),
                          "matched_minus_render": against(a, b, keys)}
        row["calls"] = {name: statistics.median(len(runs[k]["inference_metadata"]) for k in keys)
                        for name, runs in (("matched", matched), ("render", render))}
        if arm == "ood":
            row["only_render_succeeds"] = Counter(matched[k]["category"] for k in keys
                                                  if render[k]["success"] and not matched[k]["success"])
            row["only_matched_succeeds"] = Counter(matched[k]["category"] for k in keys
                                                   if matched[k]["success"] and not render[k]["success"])
        out[arm] = row
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
