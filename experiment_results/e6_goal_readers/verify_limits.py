"""Recompute the grade-interface upper bounds and matched-panel arithmetic."""

import itertools
from collections import Counter
from fractions import Fraction
from hashlib import sha256

from audit import ROOT, check, check_interval, read, same
from grade_limit import bound

READERS = {"ia": "RoboJudge", "rr": "RoboReward", "r1": "Reward-R1", "jv": "JevAny"}
PANELS = {
    "generated": "All generated",
    "partial": "Complete vs intermediate",
    "lowest": "Complete vs lowest",
    "realistic": "Intermediate, realistic contact",
    "world": "WorldFailBench",
    "world_unique": "WorldFailBench, unique",
    "terminal": "Execution endings",
    "transition": "Paired success frames",
}


def tables(q):
    res = q["generated"]["result"]
    columns = [*READERS, "three", "four"]
    panels = {k: v["ceilings"] for k, v in res.items() if "ceilings" in v}
    panels.update(q["executions"])
    limits = [
        "| Panel | RoboJudge | RoboReward | Reward-R1 | JevAny | Three | Four | Conflicts |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, panel in PANELS.items():
        values = panels[key]
        last = values.get("four", values["three"])
        cols = [format(values[k]["maximum"], ".2%") if k in values else "—" for k in columns]
        limits.append(f"| {panel} | " + " | ".join(cols) + f' | {last["mixed"]}/{last["symbols"]} |')

    ranking = [
        "| Reader | Complete called | Intermediate called | Lowest called | AUC vs intermediate | AUC vs lowest | Matched AUC vs intermediate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in {**READERS, "mean": "Equal mean"}.items():
        a, b = (res[k]["methods"][name] for k in ("partial", "lowest"))
        check(a["tp"] == b["tp"], "Different positives")
        ranking.append(f'| {label} | {a["tp"]}/196 | {a["fp"]}/318 | {b["fp"]}/243 | '
                       f'{a["auc"]["point"]:.4f} | {b["auc"]["point"]:.4f} | {a["equal"]["point"]:.4f} |')
    return "\n".join(limits), "\n".join(ranking)


def exhaustive():
    """Enumerate every decision on small panels, including tied output symbols."""
    small = [(1, 0), (0, 4), (1, 1), (3, 2), (18, 1), (3, 0), (2, 52)]
    passed = failures = 0
    for subset in itertools.combinations_with_replacement(small, 4):
        p = sum(a for a, _ in subset)
        n = sum(b for _, b in subset)
        if not (p and n):
            continue
        attainable = []
        for call in itertools.product([-1, 0, 1], repeat=4):
            pairs = list(zip(subset, call, strict=True))
            x = sum(a for (a, _), d in pairs if d >= 0)
            y = sum(b for (_, b), d in pairs if d >= 0)
            tp = sum(a for (a, _), d in pairs if d == 1)
            fp = sum(b for (_, b), d in pairs if d == 1)
            if 5*x >= 4*p and 5*y >= 4*n and fp*50 <= y:
                attainable.append((Fraction(tp, x) + Fraction(y-fp, y))/2)
        result = bound([[a, b, k] for (a, b), k in Counter(subset).items()])
        check(max(attainable) == Fraction(result["ratio"]), "Exhaustive ceiling mismatch")
        if result["meets"]:
            passed += 1
        else:
            failures += 1
    check(passed and failures, "Need both decisions")


def verify_limits():
    exhaustive()
    q = read("grade-limits")
    bench = read("robojudge")["completion"]["full_vs_other"]
    anchors = read("thresholds")
    for file, code in q["code"].items():
        check(file in {"grade_limit.py", "near_goal.py"}, "Unexpected source")
        check(code == sha256((ROOT / file).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "Code drift")
    check(q["conflicts"] == anchors["conflicts"], "Changed WorldFailBench labels")
    z = q["generated"]
    check((z["seed"], z["draws"], z["group_count"]) == (19122026, 10000, 558), "Grouping")
    res = z["result"]
    limits = {k: v["ceilings"] for k, v in res.items() if "ceilings" in v}
    limits.update(q["executions"])
    check(limits.keys() == PANELS.keys(), "Missing panel")
    for k, v in limits.items():
        expect = set(READERS) | {"three", "four"}
        if k.startswith("world"):
            expect -= {"four", "jv"}
        check(set(v) == expect, "Reader coverage")
        ref = res[k] if k in res else anchors["samples"][k]["rules"]["ia"]
        for name, value in v.items():
            hist = value["multiplicities"]
            check(dict(multiplicities=hist, **bound(hist)) == value, "Ceiling mismatch")
            check((value["positive"], value["negative"]) == (ref["positive"], ref["negative"]), "Counts")
            count = {"three": 3, "four": 4}.get(name, 1)
            check(0 < value["symbols"] <= 6**count, "Impossible number of symbols")
        triple = v["three"]["maximum"]
        check(triple >= max(v[u]["maximum"] for u in ("rr", "ia", "r1")), "Joint information loss")
        if "four" in v:
            check(v["four"]["maximum"] >= max(triple, v["jv"]["maximum"]), "Fourth model")
    sizes = {"generated": (196, 604, 69, 94), "partial": (196, 318, 44, 55),
             "lowest": (196, 243, 26, 32), "realistic": (88, 137, 11, 13)}
    for key, panel in res.items():
        p, n = panel["positive"], panel["negative"]
        for method, r in panel["methods"].items():
            if key in sizes:
                check((p, n, r["groups"], r["within"][2]) == sizes[key], "Subgroup counts")
            else:
                check(key == "omitting_overlap" and p in (195, 196) and n in (317, 318)
                      and p+n in (513, 514), "Overlap sensitivity")
            check(r["pairs"] == p*n and 0 <= r["wins"] <= p*n-r["ties"] <= p*n, "Pairs")
            check(0 <= r["tp"] <= p and 0 <= r["fp"] <= n, "Grade calls")
            same(r["auc"]["point"], (r["wins"]+.5*r["ties"])/r["pairs"])
            same(r["fpr"]["point"], r["fp"]/n)
            for field in ("auc", "fpr", "equal"):
                check_interval(r[field])
            if key == "generated" and method != "mean":
                ref = (read("fixed-choice")["runs"]["generated"]["data"]["counts"]["choice"]
                       if method == "jv" else anchors["samples"]["generated"]["rules"][method + "_grade"])
                check((r["tp"], r["fp"]) == (ref["tp"], ref["fp"]), "Earlier grades differ")
    r = res["generated"]["methods"]["ia"]
    same(bench["marginal"]["expectation"], r["auc"]["point"])
    check(r["within"] == [81, 0, 94], "Unexpected matched comparisons")
    for name, block in z["intermediate_minus_lowest"].items():
        for metric, value in block.items():
            check_interval(value)
            same(value["point"], res["partial"]["methods"][name][metric]["point"]
                 - res["lowest"]["methods"][name][metric]["point"])
    for name, value in z["mean_minus_single"].items():
        check_interval(value)
        same(value["point"], res["partial"]["methods"]["mean"]["auc"]["point"]
             - res["partial"]["methods"][name]["auc"]["point"])
    page = (ROOT/"LEVELS.md").read_text(encoding="utf-8")
    for table in tables(q):
        check(page.count(table) == 1, "Grade ceiling or ranking table changed")
    print("Rating limits    Matched generated comparisons and exact joint grade ceilings")


if __name__ == "__main__":
    verify_limits()
