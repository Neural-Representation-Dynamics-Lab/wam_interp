"""Check that --future native episodes of the scripted runner equal the normal run with the same seed.

usage: check_native.py <native output dir> <normal output dir>

Compares every episode's outcome fields and its saved actions and simulator states. Needs numpy.
"""

import json
import sys
from pathlib import Path

import numpy as np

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
    native_dir, normal_dir = (Path(arg) for arg in sys.argv[1:3])
    native, normal = trials(native_dir), trials(normal_dir)
    same = True
    for (seed, variant), t in sorted(native.items()):
        other = normal[(seed, variant)]
        fields = [f for f in FIELDS if t[f] != other[f]]
        a = np.load(native_dir / "rollouts" / f"seed{seed}_{variant}_0.npz")
        b = np.load(normal_dir / "rollouts" / f"seed{seed}_{variant}_0.npz")
        arrays = [k for k in ("actions", "states") if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
        built = sum("shown" in call["scripted"] for call in t["inference_metadata"])
        print(seed, variant, t["category"], "success", t["success"], "steps", t["policy_steps"],
              "clips built", built, "of", len(t["inference_metadata"]), "differs:", fields + arrays or "nothing")
        same = same and not fields and not arrays
    print("ALL EQUAL" if same else "DIFFERENT")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
