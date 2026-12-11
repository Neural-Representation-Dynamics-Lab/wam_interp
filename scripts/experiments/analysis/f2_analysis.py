"""F2 (pre-registered 2026-11-25 before any data): the price of language at a fixed imagined future. Closed loop,
LIBERO-Goal, env task A (A's goal scored as success) with rival B's goal scored every step. The future K/V is the
same linear mix a * A + (1 - a) * B under two tellings:
  told B: swap:Lall/kv/future@task:<a>|prompt=<B>    (recipient = B's own cache, moved a toward A's)
  told A: swap:Lall/kv/future@task<B>:<1-a>          (recipient = A's own cache, moved 1-a toward B's)
Everything except the future tokens (current-frame tokens, the action expert's text) follows the telling.

    python f2_analysis.py <out json> <n_boot> <unused> <run dir> [...]

Episode score: +1 A first, -1 B first, 0 neither. D(cell) = mean score.
Language effect L(pair, a) = D(told A, a) - D(told B, a).
PRIMARY: mean of L over pairs and a in {0.25, 0.5, 0.75}; 95% CI by bootstrap of episodes within each cell.
PRESENT: CI > 0 and est >= 0.2. ABSENT: CI inside (-0.2, 0.2). Else INCONCLUSIVE.
Sensitivity: the same mean with a bootstrap over pairs (only 4: coarse). Descriptive: D by (pair, telling, a);
crossover share a* where D = 0 by linear interpolation per telling; neither rates; rival_true_at_start counts.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

SESOI = 0.2
SHARES = (0.25, 0.5, 0.75)


def parse(cond):
    if m := re.fullmatch(r"swap:Lall/kv/future@task:([\d.]+)\|prompt=(\d+)", cond):
        return "B", round(float(m.group(1)), 4), int(m.group(2))
    if m := re.fullmatch(r"swap:Lall/kv/future@task(\d+):([\d.]+)", cond):
        return "A", round(1 - float(m.group(2)), 4), int(m.group(1))
    return None


def load(runs):
    cells = {}
    for run in runs:
        for r in json.loads(Path(run, "closed_loop", "closed_loop_summary.json").read_text()):
            p = parse(r["condition"])
            if p is None:
                continue
            telling, a, b = p
            key = (r["task_id"], b, telling, a)
            if key in cells:
                raise SystemExit(f"duplicate cell {key}")
            n, sa, sb = r["trials"], r["successes"], r["rival_successes"]
            cells[key] = {"scores": np.r_[np.ones(sa), -np.ones(sb), np.zeros(n - sa - sb)],
                          "B_at_start": r["rival_true_at_start"]}
    return cells


def lang(cells, rng=None):
    pick = (lambda x: rng.choice(x, len(x))) if rng is not None else (lambda x: x)
    pairs = sorted({(a, b) for (a, b, _, _) in cells})
    L = {}
    for pa in pairs:
        for s in SHARES:
            ka, kb = (*pa, "A", s), (*pa, "B", s)
            if ka in cells and kb in cells:
                L[(pa, s)] = pick(cells[ka]["scores"]).mean() - pick(cells[kb]["scores"]).mean()
    return L


def analyze(cells, nb):
    L = lang(cells)
    if not L:
        raise SystemExit("no complete (pair, share) cells")
    rng = np.random.default_rng(0)
    reps = [np.mean(list(lang(cells, rng).values())) for _ in range(nb)]
    lo, hi = np.quantile(reps, [0.025, 0.975]).tolist()
    est = float(np.mean(list(L.values())))
    call = "PRESENT" if lo > 0 and est >= SESOI else "ABSENT" if -SESOI < lo and hi < SESOI else "INCONCLUSIVE"
    pairs = sorted({p for p, _ in L})
    by_pair = {p: np.mean([v for (q, _), v in L.items() if q == p]) for p in pairs}
    pr = [np.mean(rng.choice(list(by_pair.values()), len(pairs))) for _ in range(nb)]
    D = {f"{a}->{b} told {t} a={s}": float(c["scores"].mean()) for (a, b, t, s), c in sorted(cells.items())}
    cross = {}
    for p in pairs:
        for t in ("A", "B"):
            xs = [s for s in SHARES if (*p, t, s) in cells]
            ys = [cells[(*p, t, s)]["scores"].mean() for s in xs]
            idx = [i for i in range(len(xs) - 1) if (ys[i] <= 0) != (ys[i + 1] <= 0)]
            cross[f"{p[0]}->{p[1]} told {t}"] = (None if not idx else float(
                xs[idx[0]] + (0 - ys[idx[0]]) * (xs[idx[0] + 1] - xs[idx[0]]) / (ys[idx[0] + 1] - ys[idx[0]])))
    return {"primary": {"est": est, "ci95": [lo, hi], "call": call, "cells": len(L)},
            "by_pair_bootstrap_ci95": np.quantile(pr, [0.025, 0.975]).tolist(),
            "L": {f"{p[0]}->{p[1]} a={s}": float(v) for (p, s), v in L.items()}, "D": D, "crossover_share_A": cross,
            "neither": {f"{a}->{b} told {t} a={s}": float((c["scores"] == 0).mean()) for (a, b, t, s), c in cells.items()},
            "B_at_start_total": int(sum(c["B_at_start"] for c in cells.values()))}


def selftest():
    rng = np.random.default_rng(0)

    def cells(effect):
        out = {}
        for pa in [(1, 8), (2, 6), (4, 0), (5, 6)]:
            for s in SHARES:
                for t in ("A", "B"):
                    p = np.clip(2 * s - 1 + (effect / 2 if t == "A" else -effect / 2), -1, 1)
                    sa = int(round(10 * max(p, 0)))
                    sb = int(round(10 * max(-p, 0)))
                    out[(*pa, t, s)] = {"scores": rng.permutation(np.r_[np.ones(sa), -np.ones(sb), np.zeros(10 - sa - sb)]),
                                        "B_at_start": 0}
        return out
    assert analyze(cells(0.6), 300)["primary"]["call"] == "PRESENT"
    assert analyze(cells(0.0), 300)["primary"]["call"] == "ABSENT"
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, runs = Path(sys.argv[1]), int(sys.argv[2]), [Path(a) for a in sys.argv[4:]]
    R = analyze(load(runs), nb)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
