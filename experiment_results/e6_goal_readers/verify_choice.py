"""Check the fixed-choice robot judge against the original input populations."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from audit import ROOT, check, counts, read, same
from verify_episodic import compare, paired
from verify_rewards import grade

PLAN = "ac98199f3bf6299d2aa2194b42ebb4d5e1d6fca89a2239761cfd02967c7964ca"
RULES = ("choice", "choice_median", "r1", "mean_median")
BINARY = set(RULES) | {"interval"}


def decisions(q):
    original = q["overall"]
    for record in [original, *q["by"].values()]:
        check(set(record["methods"]) == BINARY, "Missing decision")
        # The raw R1 grade matrix is checked separately in verify_episodic.py.
        methods = dict(record["methods"])
        methods["reference"] = methods.pop("r1")
        paired({**record, "methods": methods})
    same(original["n"], 600)
    same(original["outcomes"], 506)
    ref = original["methods"]["r1"]
    for name, effect in q["effects"].items():
        x = original["methods"][name]
        compare(effect["both"], 506, x["success"]["correct_both"], ref["success"]["correct_both"])
        for field, section in (("first", "early"), ("last", "end")):
            compare(effect[field], 600, x[section]["correct"], ref[section]["correct"])
    for label, size in (("suite", 2), ("model", 5)):
        parts = [part for k, part in q["by"].items() if k.startswith(label+"/")]
        same(len(parts), size)
        same(sum(x["outcomes"] for x in parts), 506)
        for k in BINARY:
            for outcome in ("success", "failure"):
                matrix = original["methods"][k][outcome]["matrix"]
                for i in range(3):
                    for j in range(3):
                        same(matrix[i][j], sum(x["methods"][k][outcome]["matrix"][i][j] for x in parts))


def intervals(q):
    n, table = q["n"], q["limits"]
    check(len(table) == 5 and all(len(r) == 5 for r in table), "Interval dimensions")
    check(all(k >= 0 and (i <= j or k == 0) for i, r in enumerate(table) for j, k in enumerate(r)),
          "Interval endpoints reversed")
    same(sum(map(sum, table)), n)
    same(q["single"], sum(table[i][i] for i in range(5)))
    same(q["width_sum"], sum(k*(j-i+1) for i, r in enumerate(table) for j, k in enumerate(r)))
    check(0 <= q["single_ok"] <= q["single"] <= n, "Singleton bounds")
    check(q["single_ok"] <= q["covered"] <= n - q["single"] + q["single_ok"], "Coverage bounds")
    calls = q["decisions"]
    check(len(calls) == 5 and all(len(row) == 3 for row in calls), "Bad binary table")
    same(sum(row[2] for row in calls), table[4][4])
    same(sum(row[0] for row in calls), sum(row[4] for row in table[:4]))
    check(set(q["methods"]) == set(RULES), "Missing choice readout")
    for stats in q["methods"].values():
        grade(stats, n)
        check(list(map(sum, calls)) == list(map(sum, stats["table"])), "Grade margins changed")


def benchmark(d, draws=10000):
    sources = d["by_source"]
    same(len(sources), 23)
    for part in sources.values():
        intervals(part)
    for method, value in d["equal_source"].items():
        same(value, sum(part["methods"][method]["mae"] for part in sources.values())/23)
    for key, n, groups in (("all", 2831, 1172), ("arena", 1000, 158), ("oxe", 1831, 1014)):
        panel = d["groups"][key]
        same(panel["n"], n)
        intervals(panel)
        parts = [v for k, v in sources.items() if key == "all" or ((k == "robo_arena") == (key == "arena"))]
        for item in ("n", "single", "single_ok", "width_sum", "covered"):
            same(sum(q[item] for q in parts), panel[item])
        for k in RULES:
            same(panel["methods"][k]["mae"],
                 sum(t["n"]*t["methods"][k]["mae"] for t in parts)/n)
        for group, size in (("rows", n), ("families", groups)):
            same(panel[group]["units"], size)
            same(panel[group]["draws"], draws)
            for v in panel[group]["intervals"].values():
                a, b = v["p975"]
                check(a <= v["p95"][0] <= v["p95"][1] <= b, "Inconsistent intervals")


def generated(d):
    check(set(d["counts"]) == BINARY, "Missing generated method")
    for k, r in d["counts"].items():
        a = counts(r)
        same(a.n, 800)
        same(a.pos, 196)
        if k != "r1":
            ref = d["counts"]["r1"]
            t = d["differences"][k]
            same(t["groups"], 558)
            same(t["change"], ((a.tn-ref["tn"])/604 + (a.tp-ref["tp"])/196)/2)


def digest(name):
    return sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def choice_tables(q):
    grades = q["official"]["data"]
    early = q["paired"]["data"]["overall"]["methods"]
    gen = q["generated"]["data"]["counts"]
    order = {"r1": "Reward-R1", "choice": "JevAny mode", "choice_median": "JevAny median",
             "mean_median": "Mixture median", "interval": "JevAny interval"}
    primary = [
        "| Method | Per rating | Equal sources | RoboArena | OXE | Generated hits | Generated TN | Unanswered |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    timing = [
        "| Method | Success hits | Timeout TN | Unanswered ends | Both yes | Exact change |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, label in order.items():
        r = gen[method]
        value = early[method]
        counts = value["end"]
        complete = value["success"]
        errors = ["—"] * 4
        if method != "interval":
            m = [grades["groups"][s]["methods"][method]["mae"] for s in ("all", "arena", "oxe")]
            m.insert(1, grades["equal_source"][method])
            errors = [format(v, ".4f") for v in m]
        primary.append(f"| {label} | " + " | ".join(errors) + f' | {r["tp"]}/196 | {r["tn"]}/604 | '
                       f'{800-r["answered"]} |')
        timing.append(f'| {label} | {counts["tp"]}/506 | {counts["tn"]}/94 | {600-counts["answered"]} | '
                      f'{complete["both_yes"]} | {complete["correct_both"]}/506 |')
    return ["\n".join(primary), "\n".join(timing)]


def verify_choice():
    d = read("fixed-choice")
    check(d["plan"] == PLAN and d["code"] == digest("choice_scores.py"), "Decision method changed")
    items = d["runs"]
    check(set(items) in ({"paired"}, {"paired", "official"}, {"paired", "official", "generated"}),
          "Incorrect study order")
    episodes = read("episodic")
    rewards = read("reward-benchmark")
    refs = {"paired": episodes["paired"]["profiles"]["long"], "official": rewards["profiles"]["reasoning"],
            "generated": episodes["generated"]["profile"]}
    for tag, part in items.items():
        p = part["profile"]
        check(p["earlier"] == refs[tag]["predictions"], "Reference readout changed")
        check(p["programs"]["JEV18.md"] == PLAN, "Changed treatment")
        check(p["programs"]["choice_reader.py"] == digest("choice_reader.py"), "Input recipe changed")
        check(p["revision"] == "7d02d8f62be529779be0f2f1bb348a2a36636a87", "Wrong adapter")
        check(p["code"] == "c99c5bd88c471c0c1aa5adebba6646731f0d0b46", "Wrong runtime")
        same(p["rows"], refs[tag]["n"])
    a = items["paired"]["data"]
    decisions(a)
    check(a["overall"]["methods"]["r1"] == episodes["paired"]["total"]["methods"]["r1"],
          "Different terminal control")
    if "official" in items:
        v = items["official"]["data"]
        benchmark(v)
        for k, group in v["groups"].items():
            check(group["methods"]["r1"] == rewards["scores"]["panels"][k]["methods"]["reasoning"],
                  "Official labels changed")
    if "generated" in items:
        g = items["generated"]["data"]
        generated(g)
        check(g["counts"]["r1"] == episodes["generated"]["methods"]["r1"]["full"], "Labels changed")
        page = (Path(__file__).parent / "EPISODES.md").read_text(encoding="utf-8")
        for table in choice_tables(items):
            check(page.count(table) == 1, "Five-option table drift")
    print("Choice model     Checked each available panel, score intervals and paired controls")


if __name__ == "__main__":
    verify_choice()
