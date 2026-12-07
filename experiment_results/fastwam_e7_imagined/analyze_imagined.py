"""Analyse the imagined runs as fixed in PROTOCOL.md and its 12-01 amendment.

Open loop (runs/<arm>/native, all three replacements at every call): imagined against roundtrip, where only the
path into the model differs, and against render, where only the content does, in the measures of the validity
analysis, per episode as the median over its calls and compared over episodes by exact sign-flip, ID and OOD
separately; the search at each call (the difference it starts and ends at, the start it chose, renders and seconds)
and how far the states it found are from those the render condition reaches. Closed loop (runs/ood/imagined):
successes, against the closed-loop roundtrip and render runs of the validity study and arm A by exact McNemar.
Checks that native repeats the validity native runs bitwise and that every record but the imagined one equals
theirs call by call. Writes summary.json; with --open-loop, leaves the closed loop out.
"""

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
VALIDITY = HERE.parent / "fastwam_e7_validity"
sys.path.insert(0, str(VALIDITY))
from analyze_validity import (ARM_A, MEASURES, calls, compare, quartiles, rate, same_rollouts,  # noqa: E402
                              sign_flip_p, trials)

REVISION = "36809c1"
REPLACEMENTS = ("roundtrip", "render", "imagined")
STARTS = [f"realized {k}" for k in range(9)] + ["previous", "previous moved on"]
APART = ("end_effector_m", "fingers_m", "objects_m")


def ours(folder, arm):
    for path in folder.glob("*.json"):
        state = json.loads(path.read_text())["model"]["source_state"]
        if state["dirty"] or not state["revision"].startswith(REVISION):
            raise SystemExit(f"{path} is from a dirty checkout or not from {REVISION}")
    return trials(folder, arm, ours=False)


def check(arm, native):
    reference_folder = VALIDITY / "runs" / arm / "native"
    reference = trials(reference_folder, arm)
    if set(native) != set(reference):
        raise SystemExit(f"{arm}: the episodes differ from those of the validity native runs")

    def others(trial):
        return [{n: r for n, r in c["validity"].items() if n != "imagined"} for c in trial["inference_metadata"]]

    result = {"episodes": len(native),
              "rollouts_differ": same_rollouts(native, RUNS / arm / "native", reference, reference_folder),
              "records_differ": [list(k) for k in sorted(native) if others(native[k]) != others(reference[k])],
              "roundtrip_largest_frame_difference": max(max(r["frames_vs_native"]) for t in native.values()
                                                        for r in calls(t, "roundtrip"))}
    if result["rollouts_differ"] or result["records_differ"] or result["roundtrip_largest_frame_difference"]:
        raise SystemExit(f"{arm}: checks failed, {result}")
    return result


def against(a, b, keys):
    differences = [a[k] - b[k] for k in keys]
    return {"episodes_higher": sum(d > 0 for d in differences), "episodes_lower": sum(d < 0 for d in differences),
            "median": statistics.median(differences), "sign_flip_p": sign_flip_p(differences)}


def open_loop(episodes):
    """Per measure: calls pooled and per-episode medians for each replacement, and imagined against roundtrip and
    against render over episodes. The roundtrip's frames are the decoded native future itself, so imagined is
    compared with render alone in the difference from it."""
    keys, out = sorted(episodes), {}
    for measure, get in MEASURES.items():
        medians = {name: {k: statistics.median(get(r) for r in calls(t, name)) for k, t in episodes.items()}
                   for name in REPLACEMENTS}
        row = {name: {"calls": quartiles([get(r) for t in episodes.values() for r in calls(t, name)]),
                      "episodes": quartiles(list(medians[name].values()))} for name in REPLACEMENTS}
        for other in ("roundtrip", "render"):
            if measure != "frames_vs_native" or other == "render":
                row[f"imagined_minus_{other}"] = against(medians["imagined"], medians[other], keys)
        out[measure] = row
    return out


def residual(record):
    """The difference the search ended at, mean over the eight frames of a call."""
    return statistics.mean(s["difference"] for s in record["search"])


def search(episodes):
    """The search per call (where it starts and ends, seconds, renders), per frame and per episode where it ends, how
    often each start was chosen, and how far the states found are from the render's, largest over a call's frames
    and per frame."""
    records = [r for t in episodes.values() for r in calls(t, "imagined")]
    frames = [s for r in records for s in r["search"]]
    chosen = Counter(s["start"] for s in frames)
    return {"calls": len(records),
            "start_difference": quartiles([statistics.mean(s["start_difference"] for s in r["search"])
                                           for r in records]),
            "difference": quartiles([residual(r) for r in records]),
            "difference_by_frame": np.median([[s["difference"] for s in r["search"]] for r in records],
                                             axis=0).tolist(),
            "difference_per_episode": quartiles([statistics.median(residual(r) for r in calls(t, "imagined"))
                                                 for t in episodes.values()]),
            "seconds_per_call": quartiles([sum(s["seconds"] for s in r["search"]) for r in records]),
            "renders_per_call": quartiles([sum(s["renders"] for s in r["search"]) for r in records]),
            "start_chosen": {STARTS[i]: chosen[i] / len(frames) for i in sorted(chosen)},
            "apart_from_render": {field: {"calls": quartiles([max(r["apart_from_render"][field]) for r in records]),
                                          "by_frame": np.median([r["apart_from_render"][field] for r in records],
                                                                axis=0).tolist()} for field in APART}}


def grouped(episodes, group):
    """Per group, the median over its episodes of each replacement's per-episode median executed action deviation and
    of the per-episode median search residual."""
    groups = defaultdict(list)
    for k, t in episodes.items():
        groups[group(k, t)].append(t)
    out = {}
    for g, ts in sorted(groups.items()):
        row = {name: statistics.median(statistics.median(r["action_abs_diff"]["executed"] for r in calls(t, name))
                                       for t in ts) for name in REPLACEMENTS}
        row["search_difference"] = statistics.median(statistics.median(residual(r) for r in calls(t, "imagined"))
                                                     for t in ts)
        out[str(g)] = row | {"episodes": len(ts)}
    return out


def fit_check():
    """Medians over the fit check's frames of the difference its search ended at and of the true state's own."""
    rows = json.loads((HERE / "check_fit.json").read_text())["calls"]
    return {field: float(np.median([d for r in rows for d in r[field]]))
            for field in ("difference", "true_state_difference")}


def closed_loop(native):
    runs = ours(RUNS / "ood" / "imagined", "ood")
    if set(runs) != set(native):
        raise SystemExit("the closed-loop runs cover other episodes than the open-loop ones")
    keys = sorted(native)
    references = {name: trials(VALIDITY / "runs" / "ood" / name, "ood") for name in ("roundtrip", "render")}
    references["arm_a"] = trials(ARM_A, "ood", ours=False)
    out = {"imagined": rate(runs)}
    for name, reference in references.items():
        out[name] = rate({k: reference[k] for k in keys})
        out[f"imagined_vs_{name}"] = compare(reference, runs, keys)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--open-loop", action="store_true", help="leave the closed loop out")
    args = parser.parse_args()

    summary = {"fit_check": fit_check(), "checks": {}}
    for arm in ("id", "ood"):
        native = ours(RUNS / arm / "native", arm)
        summary["checks"][arm] = check(arm, native)
        frames = [r["frames_vs_native"] for t in native.values() for r in calls(t, "imagined")]
        summary[arm] = {"open_loop": open_loop(native), "search": search(native),
                        "imagined_frames_vs_native_by_frame": np.median(frames, axis=0).tolist()}
        if arm == "id":
            summary[arm]["by_task"] = grouped(native, lambda k, t: k[0])
        else:
            summary[arm]["by_factor"] = grouped(native, lambda k, t: t["category"])
    if not args.open_loop:
        summary["ood"]["closed_loop"] = closed_loop(native)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    brief = {arm: {"action_executed": {k: v for k, v in summary[arm]["open_loop"]["action_executed"].items()
                                       if k.startswith("imagined_minus")},
                   "search_difference": summary[arm]["search"]["difference"]} for arm in ("id", "ood")}
    if not args.open_loop:
        brief["ood"]["closed_loop"] = summary["ood"]["closed_loop"]
    print(json.dumps({"fit_check": summary["fit_check"], "checks": summary["checks"], **brief}, indent=1))


if __name__ == "__main__":
    main()
