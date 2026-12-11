"""Analyse the matched runs as fixed in PROTOCOL.md.

Open loop (runs/<arm>/native, with render, matched and uncompressed at every call; the roundtrip records of the
same calls come from the validity native runs): matched against render, the roundtrip and uncompressed, and
uncompressed against render, in the measures of the validity analysis, per episode as the median over its calls and
compared over episodes by exact sign-flip, ID and OOD separately; how far the new frames are from the render's and
what the video alone changes. Closed loop (runs/<arm>/matched): successes, against the closed-loop roundtrip and
render runs of the validity study and, on OOD, the imagined run and arm A, by exact McNemar on the same episodes.
Checks that native repeats the validity native runs bitwise and that the render records equal theirs call by call.
Writes summary.json; with --open-loop, leaves the closed loop out.
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
VALIDITY = HERE.parent / "fastwam_e7_validity"
IMAGINED = HERE.parent / "fastwam_e7_imagined"
sys.path[:0] = [str(VALIDITY), str(IMAGINED)]
from analyze_imagined import against  # noqa: E402
from analyze_validity import (ARM_A, MEASURES, calls, compare, quartiles, rate, same_rollouts,  # noqa: E402
                              trials)

REVISION = "bdc8ec6"
NAMES = ("roundtrip", "render", "uncompressed", "matched")
PAIRS = (("matched", "render"), ("matched", "roundtrip"), ("matched", "uncompressed"), ("uncompressed", "render"))
FRAMES = {"uncompressed_vs_render": ("uncompressed", "frames_vs_render"),
          "matched_vs_render": ("matched", "frames_vs_render"), "video": ("matched", "frames_vs_uncompressed")}


def ours(folder, arm):
    for path in folder.glob("*.json"):
        state = json.loads(path.read_text())["model"]["source_state"]
        if state["dirty"] or not state["revision"].startswith(REVISION):
            raise SystemExit(f"{path} is from a dirty checkout or not from {REVISION}")
    return trials(folder, arm, ours=False)


def check(arm, native):
    """Native against the validity native runs, on every episode but the sensor-noise ones; then each call takes its
    roundtrip record from them."""
    reference_folder = VALIDITY / "runs" / arm / "native"
    reference = trials(reference_folder, arm)
    if set(native) != {k for k, t in reference.items() if t.get("category") != "Sensor Noise"}:
        raise SystemExit(f"{arm}: the episodes are not those of the validity native runs without sensor noise")
    result = {"episodes": len(native),
              "rollouts_differ": same_rollouts(native, RUNS / arm / "native", reference, reference_folder),
              "render_records_differ": [list(k) for k in sorted(native)
                                        if calls(native[k], "render") != calls(reference[k], "render")],
              "largest_reset_gap": max(c["validity"]["large_reset_gap"] for t in native.values()
                                       for c in t["inference_metadata"])}
    if result["rollouts_differ"] or result["render_records_differ"]:
        raise SystemExit(f"{arm}: checks failed, {result}")
    for k, trial in native.items():
        for call, other in zip(trial["inference_metadata"], reference[k]["inference_metadata"]):
            call["validity"]["roundtrip"] = other["validity"]["roundtrip"]
    return result


def open_loop(episodes):
    """Per measure: calls pooled and per-episode medians for each condition, and the pairs over episodes. The
    roundtrip's frames are the decoded native future itself, so nothing is compared with it in the difference from
    that future. For the two action measures, the share of the render's excess over the roundtrip that each new
    condition removes, from the medians over episodes."""
    keys, out = sorted(episodes), {}
    for measure, get in MEASURES.items():
        medians = {name: {k: statistics.median(get(r) for r in calls(t, name)) for k, t in episodes.items()}
                   for name in NAMES}
        row = {name: {"calls": quartiles([get(r) for t in episodes.values() for r in calls(t, name)]),
                      "episodes": quartiles(list(medians[name].values()))} for name in NAMES}
        for a, b in PAIRS:
            if measure != "frames_vs_native" or b != "roundtrip":
                row[f"{a}_minus_{b}"] = against(medians[a], medians[b], keys)
        if measure.startswith("action"):
            middle = {name: row[name]["episodes"]["median"] for name in NAMES}
            row["excess_removed"] = {name: (middle["render"] - middle[name]) / (middle["render"] - middle["roundtrip"])
                                     for name in NAMES[2:]}
        out[measure] = row
    return out


def frames(episodes):
    """Frame error of the new conditions against render and of the video alone: over calls (mean of a call's eight
    frames) and per frame."""
    out = {}
    for name, (condition, field) in FRAMES.items():
        rows = [r[field] for t in episodes.values() for r in calls(t, condition)]
        out[name] = {"calls": quartiles([statistics.mean(row) for row in rows]),
                     "by_frame": np.median(rows, axis=0).tolist()}
    return out


def grouped(episodes, group):
    """Per group, the median over its episodes of each condition's per-episode median executed action deviation."""
    groups = defaultdict(list)
    for k, t in episodes.items():
        groups[group(k, t)].append(t)
    return {str(g): {name: statistics.median(statistics.median(r["action_abs_diff"]["executed"] for r in calls(t, name))
                                             for t in ts) for name in NAMES} | {"episodes": len(ts)}
            for g, ts in sorted(groups.items())}


def closed_loop(arm, native):
    runs = ours(RUNS / arm / "matched", arm)
    if set(runs) != set(native):
        raise SystemExit(f"{arm}: the closed-loop runs cover other episodes than the open-loop ones")
    keys = sorted(native)
    references = {name: trials(VALIDITY / "runs" / arm / name, arm) for name in ("roundtrip", "render")}
    if arm == "ood":
        references["imagined"] = trials(IMAGINED / "runs/ood/imagined", arm, ours=False)
        references["arm_a"] = trials(ARM_A, arm, ours=False)
    out = {"matched": rate(runs)}
    for name, reference in references.items():
        out[name] = rate({k: reference[k] for k in keys})
        out[f"matched_vs_{name}"] = compare(reference, runs, keys)
    if arm == "ood":
        factors = defaultdict(list)
        for k in keys:
            factors[runs[k]["category"]].append(k)
        out["by_factor"] = {factor: {"episodes": len(ks), "matched": sum(runs[k]["success"] for k in ks),
                                     **{name: sum(reference[k]["success"] for k in ks)
                                        for name, reference in references.items()}}
                            for factor, ks in sorted(factors.items())}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--open-loop", action="store_true", help="leave the closed loop out")
    args = parser.parse_args()

    summary = {"checks": {}}
    for arm in ("id", "ood"):
        native = ours(RUNS / arm / "native", arm)
        summary["checks"][arm] = check(arm, native)
        summary[arm] = {"open_loop": open_loop(native), "frames": frames(native)}
        if arm == "id":
            summary[arm]["by_task"] = grouped(native, lambda k, t: k[0])
        else:
            summary[arm]["by_factor"] = grouped(native, lambda k, t: t["category"])
        if not args.open_loop:
            summary[arm]["closed_loop"] = closed_loop(arm, native)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    brief = {arm: {"action_executed": {k: v for k, v in summary[arm]["open_loop"]["action_executed"].items()
                                       if "_minus_" in k or k == "excess_removed"},
                   "closed_loop": summary[arm].get("closed_loop")} for arm in ("id", "ood")}
    print(json.dumps({"checks": summary["checks"], **brief}, indent=1))


if __name__ == "__main__":
    main()
