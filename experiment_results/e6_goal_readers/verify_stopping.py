"""Verify raw, camera-aligned and negative-control totals for the stopping analysis."""
from __future__ import annotations

import hashlib

from audit import ROOT, check, check_fields, read, same
from stop_stats import EXT, LEVELS, METHODS, PROGRESS, TITLES, combined, contrasts, fields, resample
from verify_rating_tables import pct, table


def confusion(a):
    p, n = a["positive"], a["negative"]
    check(min(p, n, a["tp"], a["fn"], a["tn"], a["fp"]) >= 0, "Negative count")
    same(a["tp"] + a["fn"], p)
    same(a["fp"] + a["tn"], n)
    same(a["ba"], .5*(a["tp"]/p + a["tn"]/n) if n and p else None)


def scheduled(a):
    confusion(a)
    p, n = a["positive"], a["negative"]
    same(len(a["yes"]), 5)
    same(len(a["timeout"]), 5)
    same(a["yes"][-1], a["tp"])
    same(a["timeout"][-1], a["fp"])
    same(a["yes"][-2], a["before"])
    same(a["tp"] - a["exact"], a["before"] - a["reverse"])
    check(0 <= a["exact"] <= a["tp"] and 0 <= a["reverse"] <= a["before"], "Invalid timing")
    check(0 <= p-a["tp"]-a["reverse"], "Too many calls on successful pairs")
    check(max(a["yes"][:-1]) <= a["early"] <= min(p, sum(a["yes"][:-1])), "Early call mismatch")
    check(max(a["timeout"]) <= a["ambiguous_timeout"] <= min(n, sum(a["timeout"])), "Timeout mismatch")
    same(a["adjacent"], .5*(1+(a["tp"]-a["before"])/p) if p else None)


def physical(data, positive, n):
    check(set(data["methods"]) == set(METHODS), "Missing methods")
    for a in data["methods"].values():
        scheduled(a)
        same(a["positive"], positive)
        same(a["negative"], n-positive)
        for column, size in [("policy", 5), ("appearance", 2)]:
            items = a[column]
            same(len(items), size)
            for x in items.values():
                scheduled(x)
                same(x["positive"]+x["negative"], n/size)
            for h in ("positive", "negative", "tp", "fp", "exact", "early", "reverse", "before", "ambiguous_timeout"):
                same(sum(v[h] for v in items.values()), a[h])
            for h in ("yes", "timeout"):
                for i, count in enumerate(a[h]):
                    same(sum(v[h][i] for v in items.values()), count)


def draws(panel, world, replay):
    groups = panel["groups"]
    same(len(groups), 5 if world else 10)
    check(panel["columns"] == fields(world), "Wrong counts column order")
    if world:
        same(sum(map(len, groups)), 50)
    for group in groups:
        for row in group:
            check(len(row) == len(panel["columns"]) and min(row) >= 0, "Wrong group shape")
            check(sum(row[:2]) in ((20, 40, 60) if world else (10,)), "Incorrect group size")
    total = combined(groups, world)
    if world:
        same(total["sides"], 92)
        same(total["positive"], 642)
        same(total["negative"], 558)
    for key, a in panel["methods"].items():
        if key not in PROGRESS:
            confusion(a)
            same(a["positive"], total["positive"])
            same(a["negative"], total["negative"])
            for k in (("tp", "fp") if world else ("tp", "fp", "exact", "before")):
                same(total[key+"_"+k], a[k])
        if world:
            rank = a["rank"]
            same(rank["variants"], 92)
            same(rank["comparisons"], 1718)
            same(rank["wins"] + rank["ties"] + rank["losses"], 1718)
            same(total[key+"_credit"]/92, rank["share"])
    check_fields(panel["contrasts"], contrasts(total, world))
    for intervals in panel["bootstrap"].values():
        check(intervals.keys() == panel["contrasts"].keys(), "Missing uncertainty")
        for k, r in intervals.items():
            check(0 <= r["valid"] <= 10000, "Impossible valid count")
            if r["valid"] >= 9500:
                check(r["ci975"][0] <= r["ci95"][0] <= r["ci95"][1] <= r["ci975"][1], "Invalid intervals")
            else:
                check(r["ci95"] is None and r["ci975"] is None, "Unsupported interval")
    if replay:
        for mode, content in resample(groups, world).items():
            for k, r in content.items():
                check_fields(panel["bootstrap"][mode][k], r)


def orientation(data):
    names = ["identity", "left_right", "up_down", "both"]
    for key, count in [("world", 1200), ("bridge", 424)]:
        d = data["orientation"][key]
        rows = list(d["tasks"].values())
        same(sum(r["n"] for r in rows), count)
        for r in rows:
            same(sum(r["wins"]), r["n"])
        for j, x in enumerate(d["average"]):
            same(sum(r["mean"][j] for r in rows)/len(rows), x)
        check(names[d["average"].index(min(d["average"]))] == d["selected"] == "left_right",
              "Wrong global orientation")
    w = data["external"]["methods"]
    check(set(w) == set(EXT + PROGRESS), "Missing external score")
    for key in ("", "_flip"):
        check(w["v23"+key] == w["zero"+key], "Inconsistent v23")
    check(w["pixels"] == w["pixels_flip"], "Motion changed under reflection")
    same(data["external"]["short"], 0)
    for v in data["external"]["check"].values():
        check(v < 1e-4, "CPU replay exceeded tolerance")
    for r in data["other"]["methods"].values():
        for k, n in [("generated", 383), ("reference", 41)]:
            check(len(r[k]) == 2 and all(0 <= x <= n for x in r[k]), "Invalid transferred counts")
        a = r["rank"]
        same(a["eligible_scenes"], 26)
        same(a["pairs"], 211)
        same(a["equal_scene"]["gain"], a["equal_scene"]["endpoint"] - a["equal_scene"]["opening"])


def tables(data):
    result = {}
    for name in ("development", "held"):
        if name not in data:
            continue
        rows = []
        for k in METHODS:
            x = data[name]["methods"][k]
            rows.append([TITLES[k], x["tp"], x["fp"], pct(x["ba"]), x["before"], x["exact"],
                         pct(x["adjacent"]), x["early"]])
        result[name] = table(["Method", "TP", "FP", "Final BA", "Yes at T−1", "Exact",
                              "Adjacent BA", "Early"], rows)
    w = data["external"]["methods"]
    rows = []
    for k in ("pixels", "any_head", "zero", "level", "rise", "end", "timing", "v01", "locked"):
        row = [TITLES[k]]
        for suffix in ("", "_flip"):
            v = w[k+suffix]
            row.extend([v["tp"], v["fp"], pct(v["ba"]), pct(v["rank"]["share"])])
        rows.append(row)
    result["world"] = table(["Method", "TP", "FP", "BA", "Ordering", "Aligned TP", "Aligned FP",
                             "Aligned BA", "Aligned ordering"], rows)
    return result


def confirm_extra(data):
    from stop_rule import answer, measure

    z = data["conservative"]
    expected = "e3bcc04262edb6c9c00ed911a7126c9e9fade2f82efcc0bd762b21457c3923ef"
    check(z["decision"] == expected, "Unexpected cutoff revision")
    import json
    canonical = json.dumps(z["config"], sort_keys=True, indent=1, allow_nan=False).encode() + b"\n"
    check(hashlib.sha256(canonical).hexdigest() == expected, "Cutoff record changed")
    raw = (ROOT/"stop_rule.py").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == z["config"]["choice"], "Changed classification code")
    c = z["config"]["rule"]
    check_fields(c, dict(failures=94, successes=506, positive_rank=50, negative_rank=1))
    check(answer(c["negative_below"], c) == answer(c["positive_above"], c) == -1, "Wrong tie convention")

    def block(item, p, n):
        a, b = item["conservative"], item["selective"]
        for x in (a, b):
            same(x["positive"], p)
            same(x["negative"], n)
            check(min(x[k] for k in ("tp", "tn", "fp", "fn", "unknown_positive", "unknown_negative")) >= 0,
                  "Negative answered or missing counts")
            check_fields(x, measure(x))
        same(a["unknown_positive"]+a["unknown_negative"], 0)
        for f in ("tp", "fp"):
            same(a[f], b[f])
        same(a["tn"], b["tn"]+b["unknown_negative"])
        same(a["fn"], b["fn"]+b["unknown_positive"])

    for key in ("development", "held"):
        r = data[key]["methods"]["rise"]
        block(z[key]["final"], r["positive"], r["negative"])
        block(z[key]["adjacent"], r["positive"], r["positive"])
        for k in ("conservative", "selective"):
            same(z[key]["final"][k]["tp"], z[key]["adjacent"][k]["tp"])
            same(z[key]["final"][k]["unknown_positive"], z[key]["adjacent"][k]["unknown_positive"])
    block(z["native"], 642, 558)
    block(z["aligned"], 642, 558)
    for tag, counts in z["more"]["comparisons"].items():
        a, b = tag.split("__")
        totals = data["external"]["methods"]
        check(len(counts) == 3 and all(len(x) == 3 and min(x) >= 0 for x in counts), "Bad rank matrix")
        for j, matrix in [(a, counts), (b, zip(*counts))]:
            rank = z["more"]["unused"] if j == "unused" else totals[j]["rank"]
            check([sum(x) for x in matrix] == [rank[k] for k in ("losses", "ties", "wins")], "Bad pair counts")


def extra_table(data):
    rows = []
    c = data["conservative"]
    for title, r in [("Development endings", c["development"]["final"]),
                     ("Development adjacent", c["development"]["adjacent"]),
                     ("New endings", c["held"]["final"]), ("New adjacent", c["held"]["adjacent"]),
                     ("WorldFailBench", c["native"]), ("WorldFailBench aligned", c["aligned"])]:
        for rule in ("conservative", "selective"):
            v = r[rule]
            rows.append([title, "All" if rule == "conservative" else "Abstain", v["tp"], v["fp"],
                         v["unknown_positive"], v["unknown_negative"], pct(v["answered_ba"]),
                         pct(v["answered_fpr"]), pct(v["lower_ba"])])
    return table(["Test", "Rule", "TP", "FP", "Skip +", "Skip −", "BA", "FPR", "Lower BA"], rows)


def verify_stopping(replay=False):
    data = read("stopping")
    for script in ("stop_stats.py", "stop_reader.py", "orient_reader.py"):
        b = (ROOT/script).read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(b).hexdigest() == data["source"][script], "Changed score calculation")
    physical(data["development"], 506, 600)
    for key, v in data["development"]["methods"].items():
        check(key == "zero" or v["fp"] <= 1, "Calibration exceeded the timeout limit")
    r = read("cameras")["results"]["front"]["overall"]
    physical(data["held"], r["success"], r["n"])
    orientation(data)
    confirm_extra(data)
    for k in PROGRESS:
        same(data["external"]["methods"][k]["rank"]["share"], read("linked-settings")["ordering"][k]["average"])
    draws(data["held"], False, replay)
    draws(data["external"], True, replay)
    article = (ROOT/"ENDINGS.md").read_text(encoding="utf-8")
    for k, text in {**tables(data), "conservative": extra_table(data)}.items():
        check(article.count(text) == 1, f"Check stopping table {k}")
    print("Stop analysis    Earlier 600, fresh starts, two external checks" + (", intervals replayed" if replay else ""))


if __name__ == "__main__":
    verify_stopping(replay=True)
