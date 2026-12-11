"""Analyse the intervention validity runs as fixed in PROTOCOL.md.

Open loop (runs/<arm>/native): per call, render against roundtrip in action deviation, latent difference, VAE
reconstruction error and frame-to-frame differences, summarised per episode as the median over its calls and
compared over episodes with an exact sign-flip test, ID and OOD separately. Closed loop (runs/<arm>/render and
roundtrip): successes, render against roundtrip by exact McNemar, and on OOD against arm A. Checks that native
repeats the normal run, that roundtrip on the OOD source episodes repeats the roundtrip runs of the arm A checks,
and that the roundtrip frames equal the decoded native future. Writes summary.json. Needs numpy.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
sys.path.insert(0, str(RESULTS / "fasterwam_e7_pilot"))
from analyze import mcnemar, wilson  # noqa: E402

REVISIONS = ("bbfb1eb", "2875a37")  # 2875a37 changes only the ID reset (PROTOCOL.md amendment)
OUTCOME = ("success", "policy_steps", "inference_calls", "termination_reason")
REPLACEMENTS = ("roundtrip", "render")
NORMAL = {"id": RESULTS / "fastwam_e7_normal/id/normal", "ood": RESULTS / "fastwam_e7_seeds/ood/normal"}
ARM_A = RESULTS / "fastwam_e7_checks/source/ood/rollout"
CHECKS_ROUNDTRIP = RESULTS / "fastwam_e7_checks/source/ood/roundtrip"
SIGN_FLIP_UNITS = 10_000  # differences are rounded to this many steps of the largest one for the exact test


def key(arm, report, trial):
    return (trial["task_id"], trial["trial_index"]) if arm == "id" else (report["config"]["seed"], trial["task_id"])


def rollout_name(arm, report, trial):
    return f"seed{report['config']['seed']}_{trial['task_id']}_{trial['trial_index']}.npz"


def trials(folder, arm, *, ours=True):
    out = {}
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        state = report["model"]["source_state"]
        if not report.get("completed"):
            raise SystemExit(f"{path} did not complete")
        if ours and (state["dirty"] or not state["revision"].startswith(REVISIONS)):
            raise SystemExit(f"{path} is from a dirty checkout or not from {REVISIONS}")
        for t in report["trials"]:
            k = key(arm, report, t)
            if k in out:
                raise SystemExit(f"{k} appears twice in {folder}")
            out[k] = {**t, "rollout": rollout_name(arm, report, t)}
    return out


def same_rollouts(ours, folder, reference, reference_folder):
    differ = []
    for k in sorted(ours):
        a = np.load(folder / "rollouts" / ours[k]["rollout"])
        b = np.load(reference_folder / "rollouts" / reference[k]["rollout"])
        if any(a[f].shape != b[f].shape or not np.array_equal(a[f], b[f]) for f in ("actions", "states")):
            differ.append(list(k))
    return differ


def calls(trial, name):
    return [c["validity"][name] for c in trial["inference_metadata"]]


MEASURES = {
    "action_executed": lambda r: r["action_abs_diff"]["executed"],
    "action_chunk": lambda r: r["action_abs_diff"]["chunk"],
    "latent_difference": lambda r: r["future_abs_diff"],
    "reconstruction": lambda r: statistics.mean(r["reconstruction"]),
    "frame_steps": lambda r: statistics.mean(r["frame_steps"][1:]),
    "frames_vs_native": lambda r: statistics.mean(r["frames_vs_native"]),
}


def sign_flip_p(differences):
    """Exact two-sided sign-flip p of the summed differences, after rounding them to SIGN_FLIP_UNITS steps."""
    scale = SIGN_FLIP_UNITS / max(abs(d) for d in differences) if any(differences) else 1.0
    units = [int(round(abs(d) * scale)) for d in differences]
    total = sum(units)
    counts = np.zeros(2 * total + 1)
    counts[total] = 1.0
    for u in units:
        if u:
            counts = np.roll(counts, u) + np.roll(counts, -u)
        else:
            counts = 2 * counts
    observed = abs(sum(int(round(d * scale)) for d in differences))
    sums = np.arange(-total, total + 1)
    return float(counts[np.abs(sums) >= observed].sum() / 2 ** len(differences))


def quartiles(values):
    q = np.percentile(values, [25, 50, 75])
    return {"n": len(values), "median": float(q[1]), "iqr": [float(q[0]), float(q[2])]}


def open_loop(episodes):
    """Per measure: calls pooled, per-episode medians, and render against roundtrip over episodes."""
    out = {}
    for measure, get in MEASURES.items():
        row = {}
        per_episode = {}
        for name in REPLACEMENTS:
            values = [get(r) for t in episodes.values() for r in calls(t, name)]
            per_episode[name] = {k: statistics.median(get(r) for r in calls(t, name)) for k, t in episodes.items()}
            row[name] = {"calls": quartiles(values), "episodes": quartiles(list(per_episode[name].values()))}
        differences = [per_episode["render"][k] - per_episode["roundtrip"][k] for k in sorted(episodes)]
        row["render_minus_roundtrip"] = {"episodes_higher": sum(d > 0 for d in differences),
                                         "episodes_lower": sum(d < 0 for d in differences),
                                         "median": statistics.median(differences), "sign_flip_p": sign_flip_p(differences)}
        out[measure] = row
    native_steps = [statistics.mean(c["validity"]["native"]["frame_steps"][1:])
                    for t in episodes.values() for c in t["inference_metadata"]]
    out["frame_steps"]["native"] = {"calls": quartiles(native_steps)}
    return out


def by_frame(episodes):
    """Median over calls of the render's difference from the decoded native future, for frames 1 to 8."""
    rows = np.array([r["frames_vs_native"] for t in episodes.values() for r in calls(t, "render")])
    return np.median(rows, axis=0).tolist()


def latent_channels(episodes):
    """Median over calls of each channel's mean and standard deviation, per condition."""
    out = {}
    for name in ("native", *REPLACEMENTS):
        stats = [c["validity"][name]["latent"] for t in episodes.values() for c in t["inference_metadata"]]
        out[name] = {s: np.median([x[s] for x in stats], axis=0).tolist() for s in ("mean", "std")}
    return out


def render_vs_live(episodes, skip=()):
    checked = [d for k, t in episodes.items() if t.get("category") not in skip for c in t["inference_metadata"]
               for d in c["validity"]["render_vs_live_previous_call"] or []]
    return {camera: {"frames": len(checked), "mean": quartiles([d[camera]["mean"] for d in checked]),
                     "largest_pixel": max(d[camera]["max"] for d in checked)} for camera in ("agentview", "wrist")}


def grouped(episodes, group):
    """Per group, the median over its episodes of the render's per-episode median executed action deviation and of
    the roundtrip's."""
    groups = defaultdict(list)
    for k, t in episodes.items():
        groups[group(k, t)].append(t)
    return {str(g): {name: statistics.median(statistics.median(r["action_abs_diff"]["executed"] for r in calls(t, name))
                                             for t in ts) for name in REPLACEMENTS} | {"episodes": len(ts)}
            for g, ts in sorted(groups.items())}


def compare(reference, arm, keys):
    only_arm = sum(arm[k]["success"] and not reference[k]["success"] for k in keys)
    only_reference = sum(reference[k]["success"] and not arm[k]["success"] for k in keys)
    return {"only_arm": only_arm, "only_reference": only_reference, "mcnemar_p": mcnemar(only_arm, only_reference)}


def rate(runs):
    k, n = sum(t["success"] for t in runs.values()), len(runs)
    return {"successes": k, "n": n, "wilson95": wilson(k, n)}


def main():
    summary = {"checks": {}}
    for arm in ("id", "ood"):
        folder = HERE / "runs" / arm
        native = trials(folder / "native", arm)
        normal = trials(NORMAL[arm], arm, ours=False)
        if arm == "id":
            differ = [list(k) for k in sorted(native) if any(native[k][f] != normal[k][f] for f in OUTCOME)]
        else:
            normal = {k: normal[k] for k in native}
            differ = same_rollouts(native, folder / "native", normal, NORMAL[arm])
        roundtrip_frames = max(max(r["frames_vs_native"]) for t in native.values() for r in calls(t, "roundtrip"))
        summary["checks"][arm] = {"native_episodes": len(native), "native_differs_from_normal": differ,
                                  "roundtrip_largest_frame_difference": roundtrip_frames}
        if differ or roundtrip_frames:
            raise SystemExit(f"{arm}: checks failed, {summary['checks'][arm]}")

        closed = {name: trials(folder / name, arm) for name in REPLACEMENTS if (folder / name).exists()}
        result = {"open_loop": open_loop(native), "render_frames_vs_native_by_frame": by_frame(native),
                  "latent_channels": latent_channels(native),
                  "render_vs_live": render_vs_live(native, skip=("Sensor Noise",)),
                  "closed_loop": {name: rate(runs) for name, runs in closed.items()}}
        if arm == "id":
            result["by_task"] = grouped(native, lambda k, t: k[0])
        else:
            result["by_factor"] = grouped(native, lambda k, t: t["category"])
        if len(closed) == 2:
            if set(closed["render"]) != set(native) or set(closed["roundtrip"]) != set(native):
                raise SystemExit(f"{arm}: closed-loop runs cover other episodes than native")
            result["closed_loop"]["render_vs_roundtrip"] = compare(closed["roundtrip"], closed["render"], sorted(native))
        if arm == "ood" and "roundtrip" in closed:
            reference = trials(CHECKS_ROUNDTRIP, arm, ours=False)
            summary["checks"]["ood"]["roundtrip_differs_from_checks"] = same_rollouts(
                closed["roundtrip"], folder / "roundtrip", reference, CHECKS_ROUNDTRIP)
            arm_a = trials(ARM_A, arm, ours=False)
            for name, runs in closed.items():
                result["closed_loop"][f"{name}_vs_arm_a"] = compare(arm_a, runs, sorted(native))
        summary[arm] = result
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"checks": summary["checks"], **{arm: {"open_loop_action_executed":
                     summary[arm]["open_loop"]["action_executed"], "closed_loop": summary[arm]["closed_loop"]}
                     for arm in ("id", "ood")}}, indent=1))


if __name__ == "__main__":
    main()
