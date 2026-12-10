"""KF1 (pre-registered 2026-11-25 before any data): closed-loop knockout of one imagined frame x replan interval.
P1 found frame 1 drives action steps ~1-16 and frame 2 steps ~17-32 (open loop). If the robot needs a frame only for
the steps that frame covers, hiding frame 2 should cost success when steps 17-32 are executed (replan 32) and not
when they are never executed (replan 10).

    python kf_analysis.py <out json> <n_boot> <unused> <run dir> [...]

Each run: closed_loop/closed_loop_summary.json (per task x condition: trials, successes, mean_policy_steps) and
run_config.json (args.prefix_steps = replan interval). Conditions: none, knockout:frame1, knockout:frame2,
knockout:first_frame (each knockout hides 98 tokens from the action queries at every read layer).
drop(c, k) = success(none, k) - success(c, k), pooled over tasks.
PRIMARY: I = drop(frame2, 32) - drop(frame2, 10); 95% CI by bootstrap (resample tasks, then episodes within each
task x cell). PRESENT: CI > 0 and I >= 0.15. ABSENT: CI inside (-0.15, 0.15). Else INCONCLUSIVE.
Only tasks with all four primary cells (none / frame2 at 10 and 32) enter.
Secondary (descriptive, same bootstrap): drop of frame1 and first_frame at each k; mean policy steps per cell.
"""
import json
import sys
from pathlib import Path

import numpy as np

SESOI = 0.15
CONDS = ("none", "knockout:frame1", "knockout:frame2", "knockout:first_frame")
PRIMARY = [(k, c) for k in (10, 32) for c in ("none", "knockout:frame2")]


def load(runs):
    cells = {}
    for run in runs:
        k = int(json.loads(Path(run, "run_config.json").read_text())["args"]["prefix_steps"])
        for r in json.loads(Path(run, "closed_loop", "closed_loop_summary.json").read_text()):
            if r["condition"] in CONDS:
                key = (k, r["condition"], r["task_id"])
                if key in cells:
                    raise SystemExit(f"duplicate cell {key}")
                cells[key] = (r["successes"], r["trials"], r["mean_policy_steps"])
    return cells


def rates(cells, tasks, rng=None):
    tot = {}
    for t in tasks:
        for (k, c, tt), (s, n, _) in cells.items():
            if tt != t:
                continue
            x = np.r_[np.ones(s), np.zeros(n - s)]
            if rng is not None:
                x = rng.choice(x, n)
            a = tot.setdefault((k, c), [0.0, 0])
            a[0] += x.sum()
            a[1] += n
    return {kc: v[0] / v[1] for kc, v in tot.items()}


def drops(r):
    return {f"{c}@{k}": r[(k, "none")] - r[(k, c)] for (k, c) in r if c != "none" and (k, "none") in r}


def analyze(cells, nb):
    tasks = sorted({t for (_, _, t) in cells if all((k, c, t) in cells for k, c in PRIMARY)})
    if not tasks:
        raise SystemExit("no task has all four primary cells")
    est = drops(rates(cells, tasks))
    rng = np.random.default_rng(0)
    reps = [drops(rates(cells, rng.choice(tasks, len(tasks)), rng)) for _ in range(nb)]
    ci = {m: np.quantile([d[m] for d in reps if m in d], [0.025, 0.975]).tolist() for m in est}
    i_est = est["knockout:frame2@32"] - est["knockout:frame2@10"]
    i_rep = [d["knockout:frame2@32"] - d["knockout:frame2@10"] for d in reps]
    lo, hi = np.quantile(i_rep, [0.025, 0.975]).tolist()
    call = ("PRESENT" if lo > 0 and i_est >= SESOI else "ABSENT" if -SESOI < lo and hi < SESOI else "INCONCLUSIVE")
    r = rates(cells, tasks)
    steps = {f"{c}@{k}": float(np.mean([cells[(k, c, t)][2] for t in tasks if (k, c, t) in cells])) for (k, c) in r}
    return {"tasks": tasks, "primary": {"I": i_est, "ci95": [lo, hi], "call": call},
            "success": {f"{c}@{k}": v for (k, c), v in r.items()},
            "drop": {m: {"est": est[m], "ci95": ci[m]} for m in est}, "mean_policy_steps": steps}


def selftest():
    def make(f2_32):
        cells = {}
        for t in range(10):
            for k in (10, 32):
                for c in CONDS:
                    p = 1.0 if c in ("none", "knockout:first_frame") else 0.0 if c == "knockout:frame1" else (
                        f2_32 if k == 32 else 1.0)
                    cells[(k, c, t)] = (int(round(5 * p)), 5, 100.0)
        return cells
    assert analyze(make(0.4), 300)["primary"]["call"] == "PRESENT"
    assert analyze(make(1.0), 300)["primary"]["call"] == "ABSENT"
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, runs = Path(sys.argv[1]), int(sys.argv[2]), [Path(a) for a in sys.argv[4:]]
    R = analyze(load(runs), nb)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
