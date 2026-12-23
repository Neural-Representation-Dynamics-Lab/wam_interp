"""Recreate the progress-to-instruction comparisons from per-source sums."""
from __future__ import annotations

from audit import check, read, same
from ordinal import evaluate, merge


def delta(q, loss):
    return q["expectation"][loss] - q["greedy"][loss]


def check_grades(q, native):
    check(q["seed"] == 2181206 and q["groups"] == 558 and q["repeats"] == 10000, "Sampling design")
    check(set(q["ratings"]) == {"rr", "r1", "mean"}, "Fixed grades")
    p = q["physical"]
    check(len(p) == 8, "Physical sources")
    pa = evaluate(merge(p))
    same(pa["greedy"]["pearson"], native["PA"]["expectation"]["pearson"])
    same(pa["difference"], 0)
    for key, method in q["ratings"].items():
        check(set(method) == {"IA", "pooled"}, "Grade endpoints")
        for x, y, z in zip(method["IA"]["moments"], p, method["pooled"]["moments"], strict=True):
            for a, b in zip(merge([x, y]), z, strict=True):
                same(a, b, 1e-8)
        for axis, v in method.items():
            blocks = v["moments"]
            full = evaluate(merge(blocks))
            check(full["n"] == (800 if axis == "IA" else 1600), "Rating total")
            leave = [evaluate(merge(blocks[:i]+blocks[i+1:])) for i in range(8)]
            for loss in ("pearson", "mae", "mse"):
                same(full["greedy"][loss], native[axis]["expectation"][loss])
                same(full["greedy"][loss], v["scores"]["greedy"][loss])
                same(full["expectation"][loss], v["scores"]["expectation"][loss])
                d = v["contrasts"][loss]
                same(delta(full, loss), d["point"])
                same(min(delta(o, loss) for o in leave), d["leave"][0])
                same(max(delta(o, loss) for o in leave), d["leave"][1])
                check(d["ci95"][0] <= d["ci95"][1], "Interval order")
                same(full["difference"], v["scores"]["difference"])
    for k in range(8):
        a, b, c = [q["ratings"][key]["IA"]["moments"][k] for key in ("r1", "rr", "mean")]
        for j in range(6):
            same(a[j], b[j])
            same(a[j], c[j])
        same(c[6], (a[6]+b[6]+c[3])/3)
        same(c[8], (a[8]+b[8]+c[5])/3)
    print("Shared grade    ", q["ratings"]["mean"]["IA"]["scores"]["expectation"]["pearson"])


def verify_grades():
    q = read("grade-transfer")
    check_grades(q, read("robojudge")["raw_metrics"])


if __name__ == "__main__":
    verify_grades()
