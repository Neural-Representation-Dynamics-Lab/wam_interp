"""Compare the seed runs of each variant up to the end of warm-up.

usage: check_warmup.py <rollouts dir>

For every variant and every pair of seeds: the reset state, the warm-up actions and the largest state
difference at the end of warm-up. The 700 rollouts (134 MB) are not in this folder; pass the directory
that holds them. Writes warmup_check.json. Needs numpy.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44, 45, 46)
WARMUP = 30


def main():
    rollouts = Path(sys.argv[1])
    names = {}
    for path in (HERE / "ood/normal").glob("*.json"):
        for t in json.loads(path.read_text())["trials"]:
            names[t["task_id"]] = (t["category"], t["name"])
    rows = []
    for v in sorted(names):
        runs = {s: np.load(rollouts / f"seed{s}_{v}_0.npz") for s in SEEDS}
        pairs = list(itertools.combinations(SEEDS, 2))
        rows.append({
            "variant": v, "category": names[v][0], "base_task": names[v][1],
            "reset": max(float(np.abs(runs[a]["states"][0] - runs[b]["states"][0]).max()) for a, b in pairs),
            "warmup_actions": max(float(np.abs(runs[a]["actions"][:WARMUP] - runs[b]["actions"][:WARMUP]).max())
                                  for a, b in pairs),
            "end_of_warmup": max(float(np.abs(runs[a]["states"][WARMUP] - runs[b]["states"][WARMUP]).max())
                                 for a, b in pairs),
        })
    apart = [r for r in rows if r["end_of_warmup"] > 1e-9]
    summary = {
        "variants": len(rows),
        "max_reset_difference": max(r["reset"] for r in rows),
        "max_warmup_action_difference": max(r["warmup_actions"] for r in rows),
        "max_end_of_warmup_difference_others": max(r["end_of_warmup"] for r in rows if r not in apart),
        "apart_at_end_of_warmup": apart,
    }
    (HERE / "warmup_check.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
