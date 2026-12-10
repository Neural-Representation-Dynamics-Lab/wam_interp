"""F1 analysis (rule written in tasks/experiments.md before any data, 2026-11-25): video vs language fight.

    python fight_analysis.py <out json> <n_boot> <unused> <fight run dir> [...]

Each run's closed_loop_summary.json has, per env task A and condition, trials, successes (A's goal first) and
rival_successes (the told task B's goal first). Conditions: language reference `none|prompt=B`, fight
`swap:Lall/kv/future@task|prompt=B`, half `swap:Lall/kv/future@task:0.5|prompt=B`.
Capability gate: an ordered pair (A, B) enters the primary only if the language reference reaches B in >= 50%.
PRIMARY: D = mean over eligible ordered pairs of (rate A - rate B) under the fight; 95% CI by bootstrap over unordered
pairs {A, B} (both directions resampled together). CI > 0 video wins; < 0 language wins; else inconclusive.
Secondary: D under half strength; D(full) - D(half), paired over the same pairs.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def kind(cond):
    if cond.startswith("none|prompt="):
        return "language"
    if re.match(r"swap:Lall/kv/future@task:0\.5\|prompt=", cond):
        return "half"
    if re.match(r"swap:Lall/kv/future@task\|prompt=", cond):
        return "fight"
    return None


def load(runs):
    cells = {}
    for run in runs:
        (f,) = list(Path(run, "closed_loop").glob("closed_loop_summary.json"))
        for r in json.loads(f.read_text()):
            k = kind(r["condition"])
            if k is None:
                continue
            (b,) = [int(x) for x in re.findall(r"prompt=(\d+)", r["condition"])]
            if (int(r["task_id"]), b, k) in cells:          # split / retried jobs: the first complete block counts
                continue
            n = r["trials"]
            cells[(int(r["task_id"]), b, k)] = {"A": r["successes"] / n, "B": r["rival_successes"] / n,
                                                 "neither": 1 - (r["successes"] + r["rival_successes"]) / n,
                                                 "n": n, "B_at_start": r["rival_true_at_start"]}
    return cells


def analyze(cells, nb):
    pairs = sorted({(a, b) for a, b, _ in cells})
    eligible = [p for p in pairs if (p[0], p[1], "language") in cells and cells[(p[0], p[1], "language")]["B"] >= 0.5
                and (p[0], p[1], "fight") in cells]
    clusters = sorted({tuple(sorted(p)) for p in eligible})
    by = {c: [p for p in eligible if tuple(sorted(p)) == c] for c in clusters}

    def D(k, ps):
        return float(np.mean([cells[(a, b, k)]["A"] - cells[(a, b, k)]["B"] for a, b in ps]))

    rng = np.random.default_rng(0)
    out = {"pairs": len(pairs), "eligible": [list(p) for p in eligible],
           "excluded": [list(p) for p in pairs if p not in eligible]}
    for name, fn in (("fight", lambda ps: D("fight", ps)), ("half", lambda ps: D("half", ps)),
                     ("fight_minus_half", lambda ps: D("fight", ps) - D("half", ps))):
        ok = all((a, b, "half") in cells for a, b in eligible) or name == "fight"
        if not ok or not eligible:
            continue
        reps = []
        for _ in range(nb):
            ps = [p for k in rng.integers(0, len(clusters), len(clusters)) for p in by[clusters[k]]]
            reps.append(fn(ps))
        lo, hi = np.quantile(reps, [0.025, 0.975])
        out[name] = {"est": fn(eligible), "ci95": [float(lo), float(hi)]}
    if "fight" in out:
        lo, hi = out["fight"]["ci95"]
        out["call"] = "video wins" if lo > 0 else "language wins" if hi < 0 else "inconclusive"
    out["table"] = {f"{a}->{b}": {k: cells.get((a, b, k)) for k in ("language", "fight", "half")} for a, b in pairs}
    return out


def selftest():
    cells = {}
    for a, b in [(1, 9), (9, 1), (2, 8), (8, 2), (5, 6), (6, 5)]:
        cells[(a, b, "language")] = {"A": 0.0, "B": 0.9, "neither": 0.1, "n": 10, "B_at_start": 0}
        cells[(a, b, "fight")] = {"A": 0.8, "B": 0.1, "neither": 0.1, "n": 10, "B_at_start": 0}
        cells[(a, b, "half")] = {"A": 0.4, "B": 0.4, "neither": 0.2, "n": 10, "B_at_start": 0}
    cells[(7, 0, "language")] = {"A": 0.0, "B": 0.2, "neither": 0.8, "n": 10, "B_at_start": 0}   # fails the gate
    cells[(7, 0, "fight")] = {"A": 0.0, "B": 0.0, "neither": 1.0, "n": 10, "B_at_start": 0}
    R = analyze(cells, 200)
    assert R["call"] == "video wins" and abs(R["fight"]["est"] - 0.7) < 1e-9 and [7, 0] in R["excluded"], R
    assert abs(R["half"]["est"]) < 1e-9 and R["fight_minus_half"]["est"] > 0.6
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb = Path(sys.argv[1]), int(sys.argv[2])
    R = analyze(load(sys.argv[4:]), nb)
    out.write_text(json.dumps(R, indent=2))
    print(json.dumps({k: v for k, v in R.items() if k != "table"}, indent=1))
    for pair, v in R["table"].items():
        print(pair, {k: (None if c is None else f"A {c['A']:.1f} B {c['B']:.1f} none {c['neither']:.1f}")
                     for k, c in v.items()})


if __name__ == "__main__":
    main()
