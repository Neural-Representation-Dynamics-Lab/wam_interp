"""Five-way forced choice, a distributional control and selective decisions."""
from __future__ import annotations

import numpy as np

from reward_metrics import CONTRASTS, PRIMARY, distribution, intervals, median, summarize
from rewardbench import check

OUR_KEYS = ("r1", "choice", "mean_median")
LABELS = (*OUR_KEYS, "choice_median")


def predictions(items, older):
    check(len(items) == len(older) > 0, "Mismatched question counts")
    a = np.stack([distribution(item) for item in items])
    b = np.stack([distribution(item) for item in older])
    check(all(item["score"] is not None and item["logits5"] is not None for item in items),
          "Missing pointer decision")
    r1 = np.array([r["score"] or 0 for r in older])
    probability = a.cumsum(1)
    lo = (probability < .05 - 1e-12).sum(1) + 1
    hi = (probability < .95 - 1e-12).sum(1) + 1
    check(np.all((lo >= 1) & (lo <= hi) & (hi <= 5)), "Bad quantile interval")
    grades = {"r1": r1, "choice": np.argmax(a, axis=1) + 1,
              "mean_median": median(.5*(a+b)), "choice_median": median(a)}
    binary = {k: np.where(s == 0, -1, (s == 5).astype(int)) for k, s in grades.items()}
    binary["interval"] = np.where(lo == 5, 1, np.where(hi < 5, 0, -1))
    return grades, binary, lo, hi


def ordinal(rows, items, older, draws=10000):
    grades, binary, lo, hi = predictions(items, older)
    y = np.asarray([r["reference"] for r in rows])
    sources = np.asarray([r["source"] for r in rows])
    check(len(y) == len(items), "Order mismatch")

    def subset(ix):
        m = int(ix.sum())
        counts = np.bincount((lo[ix]-1)*5+hi[ix]-1, minlength=25).reshape(5, 5)
        covered = (lo <= y) & (y <= hi)
        answers = {}
        for k, value in grades.items():
            answers[k] = summarize(y[ix], np.where(value[ix] == 0, 3, value[ix]), value[ix] != 0)
        calls = np.bincount((y[ix]-1)*3 + binary["interval"][ix]+1, minlength=15)
        return {
            "n": m, "methods": answers, "limits": counts.tolist(),
            "width_sum": int((hi[ix]-lo[ix]+1).sum()), "covered": int(covered[ix].sum()),
            "single": int((lo[ix] == hi[ix]).sum()),
            "single_ok": int((ix & (lo == hi) & covered).sum()),
            "decisions": calls.reshape(5, 3).tolist(),
        }

    def paired(ix, family):
        # Reuse the paired grade-error engine, with different names and the same units.
        m = np.column_stack([abs(y[ix]-np.where(grades[k][ix] == 0, 3, grades[k][ix])) for k in OUR_KEYS])
        sample = [row for row, selected in zip(rows, ix, strict=True) if selected]
        out = intervals(sample, m, family, draws)
        rename = {**dict(zip(PRIMARY, OUR_KEYS, strict=True)), CONTRASTS[0]: "choice_minus_r1",
                  CONTRASTS[1]: "mixture_minus_choice"}
        out["intervals"] = {rename[k]: v for k, v in out["intervals"].items()}
        return out

    by_source = {str(k): subset(sources == k) for k in sorted(set(sources))}
    overall = {k: float(np.mean([t["methods"][k]["mae"] for t in by_source.values()])) for k in LABELS}
    groups = {}
    for k, ix in (("all", y > 0), ("arena", sources == "robo_arena"), ("oxe", sources != "robo_arena")):
        result = subset(ix)
        result["families"] = paired(ix, True)
        result["rows"] = paired(ix, False)
        groups[k] = result
    return {"groups": groups, "by_source": by_source, "equal_source": overall}
