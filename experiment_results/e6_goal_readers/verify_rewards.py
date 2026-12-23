"""Reconstruct the benchmark scores and matched comparison from aggregate data."""
from __future__ import annotations

from hashlib import sha256
from math import sqrt

from audit import ROOT, check, check_interval, counts, ratio, read, same
from verify_episodic import check_run, compare, verify_episodic

RULES = ("sft", "reasoning", "mixture", "sft_median", "reasoning_median")
NAMES = ("reasoning_minus_sft", "mixture_minus_reasoning")


def tau(table):
    cells = [(i, j or 3, count) for i, row in enumerate(table, 1)
             for j, count in enumerate(row) if count]
    sign, a, b = 0, 0, 0
    for i, (y, x, n) in enumerate(cells):
        for u, v, m in cells[:i]:
            direction = (y-u)*(x-v)
            sign += m*n*((direction > 0) - (direction < 0))
            a += m*n*(y != u)
            b += m*n*(x != v)
    return ratio(sign, sqrt(a*b))


def grade(rec, n):
    table = rec["table"]
    same(rec["n"], n)
    check(len(table) == 5 and all(len(row) == 6 for row in table), "Missing grade")
    check(all(isinstance(k, int) and k >= 0 for row in table for k in row), "Incorrect frequency")
    same(sum(map(sum, table)), n)
    valid, exact, close, error, bias, extra, uncertain = [0]*7
    for i, row in enumerate(table, 1):
        for j, k in enumerate(row):
            diff = (j or 3) - i
            if j:
                valid += k
                exact += k * (diff == 0)
                close += k * (abs(diff) <= 1)
            else:
                extra += k * max(5-i, i-1)
                uncertain += k * abs(diff)
            error += k * abs(diff)
            bias += k * diff
    same(rec["answered"], valid)
    same(rec["exact"], exact)
    same(rec["within_one"], close)
    same(rec["off_by_two_or_more"], valid-close)
    same(rec["mae"], error/n)
    same(rec["mae_bounds"][0], (error-uncertain)/n)
    same(rec["mae_bounds"][1], (error-uncertain+extra)/n)
    same(rec["bias"], bias/n)
    same(rec["tau_b"], tau(table))
    pos = sum(table[4])
    tp, tn = table[4][5], sum(sum(r[1:5]) for r in table[:4])
    same(rec["full_ba"], .5*(tp/pos+tn/(n-pos)) if 0 < pos < n else None)


def panel(q, parts=(), draws=10000):
    n = q["n"]
    check(0 < q["families"] <= n, "Invalid group count")
    check(set(q["methods"]) == set(RULES), "Missing rating rule")
    for k in RULES:
        result = q["methods"][k]
        grade(result, n)
        table = result["table"]
        check(list(map(sum, table)) == list(map(sum, q["methods"]["sft"]["table"])), "Class counts changed")
        if parts:
            for i, row in enumerate(table):
                for j, x in enumerate(row):
                    same(x, sum(p["methods"][k]["table"][i][j] for p in parts))
    for name, first, second in zip(NAMES, RULES[:2], RULES[1:3], strict=True):
        delta = q["methods"][second]["mae"] - q["methods"][first]["mae"]
        hist = q["paired_errors"][name]["histogram"]
        same(len(hist), 9)
        same(sum(hist), n)
        same(sum((i-4)*v for i, v in enumerate(hist))/n, delta)
        same(q["paired_errors"][name]["delta"], delta)
        for i in range(9):
            if parts:
                same(hist[i], sum(p["paired_errors"][name]["histogram"][i] for p in parts))
    for name, value in q["continuous_mae"].items():
        check(0 <= value <= 4, "Impossible MAE")
        if parts:
            same(value, sum(p["continuous_mae"][name]*p["n"] for p in parts)/n)
    if parts:
        same(q["families"], sum(p["families"] for p in parts))
        for kind, size in (("families_boot", q["families"]), ("rows_boot", n)):
            boot = q[kind]
            same(boot["units"], size)
            same(boot["draws"], draws)
            check(set(boot["intervals"]) == set(RULES[:3]+NAMES), "Missing interval")
            for label, ci in boot["intervals"].items():
                a, b = ci["p95"]
                lo, hi = ci["p975"]
                low = -4 if label in NAMES else 0
                check(low <= lo <= a <= b <= hi <= 4, "Invalid nested bootstrap intervals")


def benchmark(scores, draws=10000):
    sources = scores["sources"]
    same(len(sources), 23)
    for group in sources.values():
        panel(group)
    stats = scores["panels"]
    for key, n, n_groups in (("all", 2831, 1172), ("arena", 1000, 158), ("oxe", 1831, 1014)):
        same(stats[key]["n"], n)
        same(stats[key]["families"], n_groups)
        parts = [q for k, q in sources.items() if key == "all" or ((k == "robo_arena") == (key == "arena"))]
        panel(stats[key], parts, draws)
    for k in RULES:
        same(scores["macro_mae"][k], sum(v["methods"][k]["mae"] for v in sources.values())/len(sources))
    for k in ("sft", "reasoning"):
        coverage = scores["coverage"][k]
        same(coverage["valid"], stats["all"]["methods"][k]["answered"])
        for field in ("strict", "digit_logits"):
            check(0 <= coverage[field] <= coverage["valid"], "Invalid coverage")
    for key, groups, n in (("same_video", 222, 351), ("same_trial_task", 408, 1988)):
        table = scores["related"][key]
        same(table["groups"], groups)
        same(table["comparisons"], n)
        for z in table["methods"].values():
            same(z["wins"] + z["losses"] + z["ties"], n)
            same(z["credit"], (z["wins"]+.5*z["ties"])/n)


def matched(out, a, b):
    left = a["paired"]["total"]["methods"]["r1"]
    right = b["paired"]["total"]["methods"]["rr"]
    direct = out["paired"]
    compare(direct["both"], 506, left["success"]["correct_both"], right["success"]["correct_both"])
    for name, event in (("first", "early"), ("last", "end")):
        compare(direct[name], 600, left[event]["correct"], right[event]["correct"])
    for key, size in (("generated", 558), ("world", 60)):
        def values(r, name):
            if key == "generated":
                return counts(r[key]["methods"][name]["full"])
            return counts(r["external"]["scores"][name]["overall"])

        x, y = values(a, "r1"), values(b, "rr")
        effect = out[key]
        same(effect["groups"], size)
        same(x.pos, y.pos)
        same(x.n, y.n)
        delta = (x.tn-y.tn, x.tp-y.tp)
        check(tuple(effect["changes"]) == delta, "Changed per-class effect")
        same(effect["change"], .5*(delta[0]/(x.n-x.pos) + delta[1]/x.pos))
        compare(effect["pooled"], x.n, x.tp+x.tn, y.tp+y.tn)
        check_interval(effect["ci"])


def verify_rewards():
    verify_episodic("rr")
    one = read("episodic")
    other = read("episodic-sft")
    contrasts = read("rating-comparison")
    matched(contrasts, one, other)
    data = read("reward-benchmark")
    check(contrasts["plan"] == data["plan"] == other["paired_plan"], "Paired protocol changed")
    for key, filename in (("metric", "reward_metrics.py"), ("index", "rewardbench.py")):
        check(data[key] == sha256((ROOT/filename).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
              "Benchmark program changed")
    for name, net in (("sft", "rr"), ("reasoning", "r1")):
        info = data["profiles"][name]
        check_run(info, 2830, one["plan"], net)
        check(info["programs"]["REWARD_PAIR.md"] == data["plan"], "Paired protocol not recorded")
        for a, b in (("valid", "valid"), ("available", "digit_logits"), ("strict", "strict")):
            check(data["scores"]["coverage"][name][b] - info[a] in (0, 1), "Repeated query count")
    benchmark(data["scores"])
    print("RoboRewardBench  Verified 2,831 ratings and both matched video comparisons")


if __name__ == "__main__":
    verify_rewards()
