"""Set the injected first_frame change next to first_frame itself on ID and OOD, as fixed in PROTOCOL.md.

Seeds 42 to 46 of the 50 ID units and the 140 OOD variants. idm and first_frame are the E7.19 episodes; the four
injection conditions are in runs/ here, all on the IDM path with the future kept. Per arm and condition: successes,
the relative drop against idm with a bootstrap interval over units, McNemar and sign-flip against idm, and
first_frame's drop minus the condition's on the same resamples. Between arms: OOD minus ID per condition, and
first_frame's gap minus the condition's, each arm resampled on its own. Also whether the record runs repeat the
saved normal episodes, and the size of the recorded change. Writes summary.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
sys.path[:0] = [str(RESULTS / "fastwam_e7_first_frame_id"), str(RESULTS / "fastwam_e7_validity")]
import analyze_firstframe_id as base  # noqa: E402
from analyze_validity import compare, sign_flip_p  # noqa: E402

INJECTIONS = ("inject_oodbank", "inject_idbank", "seq_oodbank", "seq_idbank")
CONDITIONS = ("idm", "first_frame", *INJECTIONS)
SEEDS, BOOT = base.SEEDS, base.BOOT
RECORD_SEED = 42
REVISION = "1877de3"
FIELDS = ("success", "policy_steps", "inference_calls", "termination_reason", "seed", "initial_state_index")
SAVED_NORMAL = {"id": RESULTS / "fastwam_e7_normal/id/normal", "ood": RESULTS / "fastwam_e7_seeds/ood/normal"}


def unit(arm, trial):
    return (trial["task_id"], trial["trial_index"]) if arm == "id" else trial["task_id"]


def load(arm, name):
    """Episodes of one condition in runs/, keyed by (seed, unit) as in the E7.19 analysis, and its run metadata."""
    out, metadata = {}, []
    for path in sorted((HERE / "runs" / arm / name).glob("*.json")):
        report = json.loads(path.read_text())
        state = report["model"]["source_state"]
        if not report.get("completed") or report["config"]["inference_options"] != {"condition": "idm"}:
            raise SystemExit(f"{path} did not complete or did not run on the IDM path")
        if state["dirty"] or not state["revision"].startswith(REVISION):
            raise SystemExit(f"{path} is from a dirty checkout or not from {REVISION}")
        metadata.append(report["config"]["run_metadata"])
        for t in report["trials"]:
            key = report["config"]["seed"], unit(arm, t)
            if key in out:
                raise SystemExit(f"{key} appears twice under {arm} {name}")
            out[key] = t
    return out, metadata


def interval(point, draws):
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"value": float(point), "ci95": [float(low), float(high)]}


def drops(counts, index=None):
    """Relative drop of every later column against the first (idm); with index, for every resample."""
    sums = counts.sum(axis=0) if index is None else counts[index].sum(axis=1)
    return (sums[..., :1] - sums[..., 1:]) / sums[..., :1]


def arm_summary(arm, rng, checkpoints):
    runs = {c: base.load(arm, c) for c in CONDITIONS[:2]}
    banks = {}
    for name in INJECTIONS:
        runs[name], metadata = load(arm, name)
        checkpoints.update(m["checkpoint_sha256"] for m in metadata)
        banks[name] = sorted({(m["draw"], m["bank_calls"], round(m["bank_mean_abs"], 6)) for m in metadata})
    units = sorted({u for _, u in runs["idm"]})
    keys = [(s, u) for s in SEEDS for u in units]
    for name, episodes in runs.items():
        if set(episodes) != set(keys):
            raise SystemExit(f"{arm} {name} does not cover seeds {SEEDS[0]} to {SEEDS[-1]} of every unit")
    counts = np.array([[sum(runs[c][s, u]["success"] for s in SEEDS) for c in CONDITIONS] for u in units])
    point, draws = drops(counts), drops(counts, rng.integers(0, len(units), (BOOT, len(units))))
    summary = {"units": len(units), "episodes": len(keys),
               "successes": {c: int(counts[:, i].sum()) for i, c in enumerate(CONDITIONS)}}
    for i, name in enumerate(CONDITIONS[1:]):
        differences = (counts[:, i + 1] - counts[:, 0]).tolist()
        entry = {"relative_drop": interval(point[i], draws[:, i]), "pairs": compare(runs["idm"], runs[name], keys),
                 "by_unit": {"higher": sum(d > 0 for d in differences), "lower": sum(d < 0 for d in differences),
                             "equal": differences.count(0), "sign_flip_p": sign_flip_p(differences)},
                 "by_seed": {s: sum(runs[name][s, u]["success"] for u in units) for s in SEEDS}}
        if name in INJECTIONS:
            entry["first_frame_drop_minus_this"] = interval(point[0] - point[i], draws[:, 0] - draws[:, i])
            entry["pairs_against_first_frame"] = compare(runs["first_frame"], runs[name], keys)
            entry["bank"] = banks[name]
        summary[name] = entry
    return summary, point, draws


def record_summary(arm):
    """The record run against the saved normal run of the same seed, and the size of the recorded change."""
    episodes, _ = load(arm, "record")
    saved = {key: t for key, t in base.load(arm, "idm").items() if key[0] == RECORD_SEED}
    if set(episodes) != set(saved):
        raise SystemExit(f"{arm} record does not cover the seed {RECORD_SEED} episodes")
    fields = sum(any(t[f] != saved[key][f] for f in FIELDS) for key, t in episodes.items())
    rollouts = None
    if (SAVED_NORMAL[arm] / "rollouts").is_dir():
        rollouts = 0
        for seed, u in episodes:
            file = f"rollouts/seed{seed}_{u}_0.npz" if arm == "ood" else f"rollouts/seed{seed}_{u[0]}_{u[1]}.npz"
            a, b = np.load(HERE / "runs" / arm / "record" / file), np.load(SAVED_NORMAL[arm] / file)
            rollouts += any(a[k].shape != b[k].shape or not np.array_equal(a[k], b[k]) for k in ("actions", "states"))
    changes = np.abs(np.concatenate([np.array([call["first_frame_change"] for call in t["inference_metadata"]])
                                     for t in episodes.values() if t["inference_metadata"]]))
    per_episode = np.array([np.abs(np.array([call["first_frame_change"] for call in t["inference_metadata"]])).mean()
                            for t in episodes.values() if t["inference_metadata"]])
    return {"episodes": len(episodes), "episodes_differing_in_outcome_fields": int(fields),
            "episodes_differing_in_rollout": rollouts, "calls": int(len(changes)),
            "mean_abs_change": float(changes.mean()), "mean_abs_change_gripper": float(changes[:, :, -1].mean()),
            "mean_abs_change_per_episode": per_episode}


def main():
    rng = np.random.default_rng(0)
    checkpoints = set()
    summary = {"seeds": list(SEEDS), "revision": REVISION}
    summary["id"], id_point, id_draws = arm_summary("id", rng, checkpoints)
    summary["ood"], ood_point, ood_draws = arm_summary("ood", rng, checkpoints)
    saved = json.loads(sorted(SAVED_NORMAL["ood"].glob("*.json"))[0].read_text())["config"]["run_metadata"]
    if checkpoints != {saved["checkpoint_sha256"]}:
        raise SystemExit("the injection runs do not all use the checkpoint of the saved runs")
    gap, gap_draws = ood_point - id_point, ood_draws - id_draws
    summary["ood_minus_id"] = {
        name: {"relative_drop": interval(gap[i], gap_draws[:, i]),
               **({"first_frame_gap_minus_this": interval(gap[0] - gap[i], gap_draws[:, 0] - gap_draws[:, i])}
                  if name in INJECTIONS else {})}
        for i, name in enumerate(CONDITIONS[1:])}
    record = {arm: record_summary(arm) for arm in ("id", "ood")}
    sizes = {arm: record[arm].pop("mean_abs_change_per_episode") for arm in record}
    draws = np.array([rng.choice(sizes["ood"], len(sizes["ood"])).mean() - rng.choice(sizes["id"], len(sizes["id"])).mean()
                      for _ in range(BOOT)])
    record["ood_minus_id_mean_abs_change_per_episode"] = interval(sizes["ood"].mean() - sizes["id"].mean(), draws)
    summary["record"] = record
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
