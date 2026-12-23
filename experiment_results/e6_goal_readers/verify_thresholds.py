"""Synthetic exact checks and arithmetic for the whole-task operating points."""
from __future__ import annotations

import itertools

from audit import check, check_fields, read, same
from thresholds import ceiling, compare, counts, envelope, fixed


def exhaustive():
    # Different implementation: issue individual decisions at every possible
    # pair of boundaries, including empty/all-missing sides and tied scores.
    for scores in itertools.product((None, 1, 2, 3), repeat=4):
        labels = [0, 0, 1, 1]
        rank = {k: j for j, k in enumerate(sorted(set(scores)-{None}))}
        limits = range(len(rank)+1)
        result = envelope(labels, scores)
        for name in ("single", "selective"):
            totals = []
            for lo, hi in itertools.combinations_with_replacement(limits, 2):
                if name == "single" and lo != hi:
                    continue
                calls = [-1 if v is None else 0 if rank[v] < lo else 1 if rank[v] >= hi else -1
                         for v in scores]
                totals.append(fixed(labels, calls))
            keep = [x for x in totals if x["coverage_neg"] >= .8 and x["coverage_pos"] >= .8 and x["fpr"] <= .02]
            row = result[name]
            same(len(totals), row["total"])
            same(len(keep), row["eligible"])
            same(sum(x["balanced"] >= .85 for x in keep), row["met"])
            same(max((x["balanced"] for x in keep), default=None),
                 row["best"]["balanced"] if row["best"] else None)
    labels = [0]*50+[1]*50
    scores = [1]*49+[5]+[4]*15+[5]*35
    trial = envelope(labels, scores)
    # With 1/50 false positives, .70 recall is insufficient. Taking all the
    # adjacent positives or rejecting selected blocks can change feasibility.
    same(trial["fp_budget"], 1)
    same(trial["single"]["met"], 1)
    gap = envelope(labels, [1]*45 + [2]*5 + [1]*9 + [2]*8 + [3]*33)
    same(gap["single"]["met"], 0)
    same(gap["selective"]["met"], 1)
    same(gap["selective"]["best"]["balanced"], (1+33/42)/2)
    q = [None]*10 + [1]*40 + [None]*10 + [2]*40
    same(envelope(labels, q)["single"]["met"], 1)
    q[10] = None
    same(envelope(labels, q)["selective"]["eligible"], 0)
    test = compare([0, 1], {
        "a": [(1, None), (5, 5)], "b": [(1, 1), (5, 5)], "c": [(None, None), (4, 4.5)],
    })
    same(test["rules"]["majority"]["balanced"], 1)
    same(test["rules"]["unanimous"]["missing_neg"], 1)
    same(test["rules"]["unanimous"]["missing_pos"], 1)
    same(test["rules"]["equal"]["tp"], 1)
    same(test["fallback"]["a"], 1)


def rule(row, n, p):
    check_fields(row, counts(n, p, row["tn"], row["fp"], row["fn"], row["tp"]))


def check_sample(rec, n, p):
    readers = {"rr", "r1", "ia"}
    check(set(rec["fallback"]) == readers, "Unexpected source")
    check(set(rec["thresholds"]) == readers | {"equal"}, "Missing score comparison")
    check(set(rec["rules"]) == readers | {k+"_grade" for k in readers} | {"equal", "majority", "unanimous"},
          "Missing fixed decision")
    for row in rec["rules"].values():
        rule(row, n, p)
    for key, q in rec["thresholds"].items():
        point = rec["rules"][key]
        same(n - point["missing_neg"], q["evaluated_negative"])
        same(p - point["missing_pos"], q["evaluated_positive"])
        same(q["negative"], n)
        same(q["positive"], p)
        same(q["fp_budget"], n//50)
        same(q["bound"], ceiling(n, p, q["max_detections"]))
        check(q["max_detections"] <= q["evaluated_positive"], "Impossible sensitivity")
        k = q["blocks"]+1
        same(q["single"]["total"], k)
        same(q["selective"]["total"], k*(k+1)//2)
        for item in ("eligible", "met"):
            check(q["selective"][item] >= q["single"][item], "Missing single-cut solutions")
        for result in (q["single"], q["selective"]):
            check(0 <= result["met"] <= result["eligible"] <= result["total"], "Invalid count of cutoffs")
            if result["best"] is None:
                same(result["eligible"], 0)
                continue
            best = result["best"]
            rule(best, n, p)
            check(min(best["coverage_neg"], best["coverage_pos"]) >= .8 and best["fpr"] <= .02,
                  "Bad oracle coverage or false alarms")
            check(best["tp"] <= q["max_detections"] and best["balanced"] <= q["bound"] + 1e-12,
                  "Oracle exceeds its own bound")
            check((result["met"] > 0) == best["meets"], "Threshold verdict")
        if point["meets"]:
            check(q["single"]["met"] > 0, "Missed fixed cutoff")


def verify_thresholds():
    exhaustive()
    d = read("thresholds")
    a = d["samples"]
    check_sample(a["generated"], 604, 196)
    check_sample(a["terminal"], 94, 506)
    check_sample(a["transition"], 506, 506)
    for key, size in (("world", 1200), ("world_unique", 1103)):
        if key not in a:
            check(key == "world_unique" and d["conflicts"] > 0, "Missed set of unique videos")
            continue
        p = a[key]["rules"]["r1"]["positive"]
        check_sample(a[key], size-p, p)
    print("Cutoffs          Checked all pooled operating points and exact synthetic cases")


if __name__ == "__main__":
    verify_thresholds()
