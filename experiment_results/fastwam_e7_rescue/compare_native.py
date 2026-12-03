"""Check that the --future native episodes in check/native equal the seed 42 normal run.

Compares every episode's outcome fields with ../fastwam_e7_seeds and its saved actions and simulator
states with the seed 42 rollout in sources/, and prints the per-call match distances and anchor errors of
the native run. Needs numpy.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIELDS = ("success", "policy_steps", "inference_calls", "termination_reason", "seed", "initial_state_index")


def trials(folder):
    out = {}
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        if not report.get("completed"):
            raise SystemExit(f"{path} did not complete")
        out.update({(report["config"]["seed"], t["task_id"]): t for t in report["trials"]})
    return out


def main():
    native_dir, sources = HERE / "check/native", HERE / "sources"
    native, normal = trials(native_dir), trials(HERE.parent / "fastwam_e7_seeds/ood/normal")
    same = True
    for (seed, variant), t in sorted(native.items()):
        other = normal[(seed, variant)]
        fields = [f for f in FIELDS if t[f] != other[f]]
        a = np.load(native_dir / "rollouts" / f"seed{seed}_{variant}_0.npz")
        b = np.load(sources / f"seed{seed}_{variant}_0.npz")
        arrays = [k for k in ("actions", "states") if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
        rescue = [call["rescue"] for call in t["inference_metadata"]]
        print(seed, variant, t["category"], "success", t["success"], "steps", t["policy_steps"],
              "differs:", fields + arrays or "nothing",
              f"| first call source {rescue[0]['source_index']} distance {rescue[0]['distance_m']:.1e}",
              f"| max distance {max(r['distance_m'] for r in rescue):.3f}",
              f"| max anchor error {max(r['anchor_error'] for r in rescue):.3g}")
        same &= not fields and not arrays
    print("ALL EQUAL" if same else "DIFFERENT")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
