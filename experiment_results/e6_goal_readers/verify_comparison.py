"""Offline verification of whole-task comparisons before and at success."""
from __future__ import annotations

import hashlib
from itertools import product

from audit import ROOT, check, check_fields, check_interval, read, same
from comparison_order import comparisons, credit, indices


def examples():
    starts = [0]*4 + [1]*4
    models = list("aabb")*2
    views = list("xyxy")*2
    for outcomes in product([0, 1], repeat=8):
        matched = indices(outcomes, starts, models, views)
        for key, grouping in (("same_view", views), ("same_policy", models)):
            expected = [(i, j) for i in range(8) for j in range(8)
                        if outcomes[i] and not outcomes[j] and starts[i] == starts[j] and grouping[i] == grouping[j]]
            check(matched[key] == expected, "Different pairing")
        check(matched["all_successes"] == [(i, None) for i in range(8) if outcomes[i]], "Missing success")
    values = list(comparisons([(3, 4), (5, 4), (0, None)], [(0, 1), (0, 2), (1, None)]))
    check(values == [dict(AB="win", AC="tie", BC="loss"), dict(AB="win", AC="missing", BC="missing"),
                     dict(AB="loss")], "Unexpected tie or missing answer")
    same(credit(4, 1, 1, 1)["score"], .5)


def check_panel(q, panel):
    n = q["n"]
    check(0 < q["successes"] <= n and 0 <= q["timeouts"] <= n, "Invalid match sizes")
    same(len(q["by_task"]), 10)
    same(sum(q["by_task"]), n)
    same(sum(v > 0 for v in q["by_task"]), q["tasks"])
    check(q["tasks"] <= q["starts"] <= min(n, 60) and 0 < q["policies"] <= 5, "Invalid support")
    for record in q["counts"].values():
        keys = ["AB"] if panel == "all_successes" else ["AB", "AC", "BC"]
        for key in keys:
            stat = record[key]
            parts = [stat[z] for z in ["win", "loss", "tie", "missing"]]
            check(min(parts) >= 0 and sum(parts) == n, "Missing comparison")
            check_fields(stat, credit(n, stat["win"], stat["tie"], stat["missing"]))
        for field in ("score", "equal_start"):
            same(record["AB_minus_half"][field], record["AB"][field]-.5)
            for key in keys:
                check(0 <= record[key][field] <= 1, "Order credit outside [0,1]")
            if "AC" in keys:
                for key in ["BC", "AB"]:
                    same(record["AC_minus_"+key][field], record["AC"][field]-record[key][field])
        for outcome in record.values():
            for scheme in ("within", "tasks"):
                check_interval(outcome[scheme])


def verify_comparison():
    examples()
    d = read("comparison-order")
    same(d["seed"], 18122026)
    code = (ROOT / "comparison_order.py").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(code).hexdigest() == d["comparison"], "Check comparison version")
    panels = d["results"]
    all_rows = panels["all_successes"]
    main = read("prospective")
    same(all_rows["n"], main["success"])
    same(all_rows["successes"], main["success"])
    same(all_rows["timeouts"], 0)
    for k, size in (("same_view", 5), ("same_policy", 2)):
        hist = d["groups"][k]
        same(len(hist), size+1)
        same(sum(hist)*size, main["cases"])
        same(sum(i*r for i, r in enumerate(hist)), main["success"])
        same(panels[k]["n"], sum(i*(size-i)*r for i, r in enumerate(hist)))
        same(panels[k]["timeouts"], sum((size-i)*hist[i] for i in range(1, size)))
        same(panels[k]["successes"], sum(i*hist[i] for i in range(1, size)))
    expected = {k+suffix for k in ("single", "locked", "ia", "rr", "r1") for suffix in ("", "_hard")}
    for name in ("same_view", "same_policy", "all_successes"):
        check(set(panels[name]["counts"]) == expected, "Missing reader")
        check_panel(panels[name], name)
    for net, filename in (("r1", "episodic"), ("rr", "episodic-sft")):
        report = read(filename)["paired"]
        key = "logs/"+net+"-paired.jsonl"
        check(d["sources"][key] == report["profiles"]["long"]["predictions"], "Different scores")
        same(all_rows["counts"][net+"_hard"]["AB"]["score"], report["total"]["scores"]["long"]["ranks"]["emitted"]["credit"])
    print("Endings          Verified both matchings and the ordered triples")


if __name__ == "__main__":
    verify_comparison()
