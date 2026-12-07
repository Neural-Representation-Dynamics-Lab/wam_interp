"""Descriptive look for P2: what the arm does in the arm A source episodes once the source rollout has ended.

Arm A shows, at live step t, the source rollout's frames t to t + 32, and holds the source's last state once it
runs out. Per episode of the closed-loop arm A run on the 49 source episodes (fastwam_e7_checks/source/ood/rollout)
and, as a control, of the roundtrip run on the same episodes: the source's length in policy steps, the arm's joint
motion per step before and after that step, and how far the arm ends from the source's final arm pose (7 joints,
radians, mean absolute difference). Prints a table and a summary; nothing here was fixed in advance.
"""

import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKS = HERE.parent / "fastwam_e7_checks"
sys.path.insert(0, str(HERE.parent / "fastwam_e7_validity"))
from analyze_validity import trials  # noqa: E402

ARM = slice(1, 8)  # the arm's joint angles in a saved simulator state
WARMUP = 30  # steps before the first call, in which the arm is not commanded
SOURCES = {int(v): Path(p) for v, p in json.loads((CHECKS / "sources.json").read_text()).items()}


def episode(folder, k, trial):
    states = np.load(folder / "rollouts" / trial["rollout"])["states"][:, ARM]
    source = np.load(SOURCES[k[1]])["states"][:, ARM]
    end = len(source) - 1
    motion = np.abs(np.diff(states, axis=0)).mean(axis=1)
    return {"success": bool(trial["success"]), "steps": len(states) - 1 - WARMUP, "source_steps": end - WARMUP,
            "motion_before": float(motion[WARMUP:end].mean()),
            "motion_after": float(motion[end:].mean()) if len(motion) > end else None,
            "motion_last_100": float(motion[-100:].mean()),
            "end_from_source_end": float(np.abs(states[-1] - source[-1]).mean())}


def main():
    out = {}
    for name in ("rollout", "roundtrip"):
        folder = CHECKS / "source/ood" / name
        runs = trials(folder, "ood", ours=False)
        rows = {k: episode(folder, k, t) | {"category": t["category"]} for k, t in sorted(runs.items())}
        failed = [r for r in rows.values() if not r["success"]]
        succeeded = [r for r in rows.values() if r["success"]]
        out[name] = {
            "episodes": len(rows), "successes": len(succeeded),
            "success_steps_minus_source": statistics.median(r["steps"] - r["source_steps"] for r in succeeded),
            "failed": {field: {"median": statistics.median(r[field] for r in failed),
                               "range": [min(r[field] for r in failed), max(r[field] for r in failed)]}
                       for field in ("source_steps", "motion_before", "motion_after", "motion_last_100",
                                     "end_from_source_end")},
            "failed_still_at_end": sum(r["motion_last_100"] < 0.1 * r["motion_before"] for r in failed),
            "rows": {f"{k[0]}_{k[1]}": r for k, r in rows.items()}}
    (HERE / "after_source_end.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, summary in out.items():
        print(name, json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
        if name == "rollout":
            for key, r in summary["rows"].items():
                if not r["success"]:
                    print(f"  {key:10s} {r['category']:22s} source {r['source_steps']:3d}  motion before "
                          f"{r['motion_before']:.4f} after {r['motion_after']:.4f} last 100 {r['motion_last_100']:.5f}"
                          f"  end from source end {r['end_from_source_end']:.3f}")


if __name__ == "__main__":
    main()
