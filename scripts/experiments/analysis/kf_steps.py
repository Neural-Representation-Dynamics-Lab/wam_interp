"""KF1 follow-up (POST HOC, 2026-11-25, after the primary came out ABSENT): does hiding one imagined frame slow the
robot down even when it still succeeds? Paired by (task, start) against native at the same replan interval, over
episodes that succeed in both.

    python kf_steps.py <out json> <n_boot> <unused> <run dir> [...]

delta(c, k) = mean policy_steps(c) - policy_steps(none), paired; 95% CI by bootstrap (tasks, then pairs within task).
Also the interaction delta(frame2, 32) - delta(frame2, 10).
"""
import json
import sys
from pathlib import Path

import numpy as np


def load(runs):
    ep = {}
    for run in runs:
        k = int(json.loads(Path(run, "run_config.json").read_text())["args"]["prefix_steps"])
        for f in Path(run, "closed_loop").glob("*/*/libero_*.json"):
            J = json.loads(f.read_text())
            for t in J["tasks"]:
                for tr in t["trials"]:
                    cond = next(r["condition"] for r in json.loads(
                        Path(run, "closed_loop", "closed_loop_summary.json").read_text()) if r["result_path"].endswith(f.name))
                    ep[(k, cond, int(tr["task_id"]), int(tr["initial_state_index"]))] = (bool(tr["success"]),
                                                                                         int(tr["policy_steps"]))
    return ep


def pairs(ep, k, c):
    out = {}
    for (kk, cc, task, s), (ok, n) in ep.items():
        base = ep.get((k, "none", task, s))
        if kk == k and cc == c and base and ok and base[0]:
            out.setdefault(task, []).append(n - base[1])
    return out


def mean(p, tasks, rng=None):
    v = []
    for t in tasks:
        x = np.asarray(p.get(t, []), float)
        if len(x):
            v.extend(rng.choice(x, len(x)) if rng is not None else x)
    return float(np.mean(v)) if v else float("nan")


def main():
    out, nb, runs = Path(sys.argv[1]), int(sys.argv[2]), [Path(a) for a in sys.argv[4:]]
    ep = load(runs)
    conds = sorted({(k, c) for (k, c, _, _) in ep if c != "none"})
    P = {f"{c}@{k}": pairs(ep, k, c) for k, c in conds}
    tasks = sorted({t for p in P.values() for t in p})
    rng = np.random.default_rng(0)
    reps = []
    for _ in range(nb):
        ts = rng.choice(tasks, len(tasks))
        reps.append({m: mean(p, ts, rng) for m, p in P.items()})
    R = {m: {"est": mean(p, tasks), "ci95": np.nanquantile([r[m] for r in reps], [0.025, 0.975]).tolist(),
             "n_pairs": sum(len(v) for v in p.values())} for m, p in P.items()}
    if {"knockout:frame2@10", "knockout:frame2@32"} <= set(P):
        i = [r["knockout:frame2@32"] - r["knockout:frame2@10"] for r in reps]
        R["interaction_frame2"] = {"est": R["knockout:frame2@32"]["est"] - R["knockout:frame2@10"]["est"],
                                   "ci95": np.nanquantile(i, [0.025, 0.975]).tolist()}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
