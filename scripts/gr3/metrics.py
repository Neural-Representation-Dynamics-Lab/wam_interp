"""Scores shared by every goal-reader arm. Primary (the E6 goal-reader metric of #53): on each successful rollout, the
task is read as complete (all its questions Yes) at the success step AND not complete one step before. The paired
counts come from E6's own `measurement.complete_pairs`."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiment_results" / "e6_goal_readers"))
from measurement import complete_pairs  # noqa: E402


def ba(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    if y.all() or (~y).all():
        return None
    return float((p[y].mean() + (~p[~y]).mean()) / 2)


def transition(rs, pairs, yes):
    """yes(k, i) -> bool [U] answers on rollout k, frame i."""
    rows = [{"rollout": rs[k].name, "task": rs[k].task, "policy": rs[k].policy,
             "at": bool(yes(k, i1).all()), "before": bool(yes(k, i0).all())} for k, i1, i0 in pairs]
    n = len(rows)
    both = sum(r["at"] and not r["before"] for r in rows)
    at = sum(r["at"] for r in rows)
    early = sum(r["before"] for r in rows)
    matrix = [[0] * 3 for _ in range(3)]  # rows before, columns at success; order unknown, no, yes
    for r in rows:
        matrix[1 + r["before"]][1 + r["at"]] += 1
    e6 = complete_pairs(matrix)  # correct_both == both; reversed, both_yes (premature), both_no
    return {"n": n, "both_correct": both, "complete_at_success": at, "complete_one_before": early,
            "adjacent_ba": (at / n + (n - early) / n) / 2 if n else None, "e6": e6, "rows": rows}


def change_f1(rs, ex, p):
    """Adjacent rendered frames of one unit: a change is a flip of the label (truth) or of the answer (reader)."""
    tp = fp = fn = 0
    for k in np.unique(ex["r"]):
        for u in np.unique(ex["u"][ex["r"] == k]):
            m = (ex["r"] == k) & (ex["u"] == u)
            o = np.argsort(ex["i"][m])
            yt, yp = ex["y"][m][o], p[m][o]
            ct, cp = yt[1:] != yt[:-1], yp[1:] != yp[:-1]
            tp += int((ct & cp).sum())
            fp += int((~ct & cp).sum())
            fn += int((ct & ~cp).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}


def per_type(rs, ex, p):
    out = {}
    q = np.array([rs[k].questions[u] for k, u in zip(ex["r"], ex["u"])])
    for t in sorted(set(q)):
        m = q == t
        h = m & ex["h"]
        out[t] = {"n": int(m.sum()), "n_pos": int(ex["y"][m].sum()), "ba": ba(ex["y"][m], p[m]),
                  "n_near_neg": int(h.sum()), "near_neg_yes": float(p[h].mean()) if h.any() else None}
    return out


def summary(rs, ex, p, pairs):
    look = {(k, i, u): v for k, i, u, v in zip(ex["r"], ex["i"], ex["u"], p)}
    yes = lambda k, i: np.array([look[(k, i, u)] for u in range(len(rs[k].questions))])
    return {"ba_all": ba(ex["y"], p), "near_neg_yes": float(p[ex["h"]].mean()) if ex["h"].any() else None,
            "change": change_f1(rs, ex, p), "transition": transition(rs, pairs, yes),
            "transition_tol1": transition_tol(rs, pairs, yes), "per_type": per_type(rs, ex, p)}


def transition_tol(rs, pairs, yes):
    """1-frame tolerance: right if the task is first read complete at the success step or one step before it, and not
    at any rendered step 2-5 before it (frames s-5..s are all rendered)."""
    n = ok = 0
    for k, i1, i0 in pairs:
        r = rs[k]
        s = int(r.steps[i1])
        pos = {int(t): i for i, t in enumerate(r.steps)}
        early = any(yes(k, pos[t]).all() for t in range(s - 5, s - 1) if t in pos)
        hit = yes(k, i1).all() or yes(k, i0).all()
        n += 1
        ok += hit and not early
    return {"n": n, "right_within_1": ok}
