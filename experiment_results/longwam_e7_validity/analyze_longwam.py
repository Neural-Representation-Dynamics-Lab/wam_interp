"""Analyse the Long-WAM validity runs as fixed in PROTOCOL.md.

Open loop (runs/<arm>/native, with rebuilt, renoise, roundtrip and render at every call): per episode the median
over its calls, compared over episodes by exact sign-flip, ID and OOD separately: render against roundtrip in
every measure the two share, and in the action deviation also roundtrip against rebuilt and render against
renoise; the render's frame difference from the decoded own video and from the observations the episode then
reached. Closed loop (runs/<arm>/roundtrip and render): successes, each against the native run and render against
roundtrip by exact McNemar on the same episodes. Writes summary.json; with --open-loop, leaves the closed loop out.
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
sys.path[:0] = [str(HERE.parent / "fastwam_e7_validity"), str(HERE.parent / "fastwam_e7_imagined")]
from analyze_imagined import against  # noqa: E402
from analyze_validity import calls, compare, quartiles, rate, render_vs_live, trials  # noqa: E402

REVISION = "affcb74"
CLIPS = ("roundtrip", "render")
REPLACEMENTS = ("rebuilt", "renoise", *CLIPS)
# Per measure: the replacements it is recorded for, and its value in one call's record.
MEASURES = {
    "action": (REPLACEMENTS, lambda r: r["action_abs_diff"]["executed"]),
    "latents_read": (REPLACEMENTS, lambda r: r["future_abs_diff"]),
    "clean_latents": (CLIPS, lambda r: r["video_abs_diff"]),
    "reconstruction": (CLIPS, lambda r: statistics.mean(r["reconstruction"])),
    "frame_steps": (CLIPS, lambda r: statistics.mean(r["frame_steps"][1:])),
}
ACTION_PAIRS = (("render", "roundtrip"), ("roundtrip", "rebuilt"), ("render", "renoise"))


def ours(folder, arm):
    for path in folder.glob("*.json"):
        state = json.loads(path.read_text())["model"]["source_state"]
        if state["dirty"] or not state["revision"].startswith(REVISION):
            raise SystemExit(f"{path} is from a dirty checkout or not from {REVISION}")
    return trials(folder, arm, ours=False)


def open_loop(episodes):
    """Per measure: calls pooled and per-episode medians for each replacement, and the fixed comparisons over
    episodes, each with the ratio of the two medians over episodes."""
    keys, out = sorted(episodes), {}
    for measure, (names, get) in MEASURES.items():
        medians = {name: {k: statistics.median(get(r) for r in calls(t, name)) for k, t in episodes.items()}
                   for name in names}
        row = {name: {"calls": quartiles([get(r) for t in episodes.values() for r in calls(t, name)]),
                      "episodes": quartiles(list(medians[name].values()))} for name in names}
        for a, b in ACTION_PAIRS if measure == "action" else ACTION_PAIRS[:1]:
            row[f"{a}_minus_{b}"] = against(medians[a], medians[b], keys)
            row[f"{a}_over_{b}"] = row[a]["episodes"]["median"] / row[b]["episodes"]["median"]
        out[measure] = row
    return out


def frames(episodes):
    """The render's frames against the decoded own video, and against the observations the episode reached after
    the call (sensor-noise variants left out, their noise is drawn anew)."""
    apart = [statistics.mean(r["frames_vs_native"]) for t in episodes.values() for r in calls(t, "render")]
    return {"render_vs_own": quartiles(apart), "render_vs_observed": render_vs_live(episodes, skip=("Sensor Noise",))}


def grouped(episodes, group):
    """Per group, the median over its episodes of each replacement's per-episode median action deviation, and the
    native successes."""
    get = MEASURES["action"][1]
    groups = defaultdict(list)
    for k, t in episodes.items():
        groups[group(k, t)].append(t)
    return {str(g): {name: statistics.median(statistics.median(get(r) for r in calls(t, name)) for t in ts)
                     for name in REPLACEMENTS}
            | {"episodes": len(ts), "native_successes": sum(t["success"] for t in ts)}
            for g, ts in sorted(groups.items())}


def closed_loop(arm, native):
    runs = {"native": native, **{name: ours(RUNS / arm / name, arm) for name in CLIPS}}
    keys = sorted(native)
    for name in CLIPS:
        if sorted(runs[name]) != keys:
            raise SystemExit(f"{arm}: the closed-loop {name} run covers other episodes than native")
    out = {name: rate(episodes) for name, episodes in runs.items()}
    for other, name in (("native", "roundtrip"), ("native", "render"), ("roundtrip", "render")):
        out[f"{name}_vs_{other}"] = compare(runs[other], runs[name], keys)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--open-loop", action="store_true", help="leave the closed loop out")
    args = parser.parse_args()

    summary = {}
    for arm in ("id", "ood"):
        native = ours(RUNS / arm / "native", arm)
        rounding = [c["validity"]["native"]["rebuilt_error"] for t in native.values() for c in t["inference_metadata"]]
        summary[arm] = {"episodes": len(native), "native": rate(native), "largest_rebuilt_error": max(rounding),
                        "open_loop": open_loop(native), "frames": frames(native)}
        if arm == "id":
            summary[arm]["by_task"] = grouped(native, lambda k, t: k[0])
        else:
            summary[arm]["by_factor"] = grouped(native, lambda k, t: t["category"])
        if not args.open_loop:
            summary[arm]["closed_loop"] = closed_loop(arm, native)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    brief = {arm: {"native": summary[arm]["native"], "action": summary[arm]["open_loop"]["action"],
                   "closed_loop": summary[arm].get("closed_loop")} for arm in ("id", "ood")}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
