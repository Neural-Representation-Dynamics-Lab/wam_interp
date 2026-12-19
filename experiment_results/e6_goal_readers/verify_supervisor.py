"""Check terminal calls, mismatched sensors, subgroup counts and grouped contrasts."""
from __future__ import annotations

import hashlib

from audit import ROOT, check, check_interval, read, same
from supervisor_inputs import ARMS
from supervisor_runtime import PINS
from supervisor_stats import COMPARE, METHOD, NAMES, combine, intervals, passes, rows, summarize


def assert_pair(ours, ref):
    for i, key in enumerate(("success", "timeout")):
        z = ref[key]["matrix"]
        expected = [z[1][1], z[1][2], z[2][1], z[2][2]]
        check(ours[4*i:4*i+4] == expected, "Unexpected RGB readings")


def check_counts(counts, n, p):
    check(set(counts) == set(NAMES), "Missing arm")
    for item in counts.values():
        raw = summarize(item)
        check(raw["success"] == p and raw["timeout"] == n-p, "Unpaired attempts")


def check_free(data, pos, neg):
    check(set(data) == set(ARMS), "Missing format check")
    for record in data.values():
        f = record["matrix"]
        check(len(f) == 18 and all(type(t) is int and t >= 0 for t in f), "Bad format table")
        check(sum(f[:9]) == pos and sum(f[9:]) == neg, "Missing free decisions")
        valid = 2*(pos+neg)-sum(f[:3]+f[9:12])-sum(f[::3])
        check(valid == record["valid"] and f[5] == record["exact"], "Token disposition")
        yes, no = f[2]+f[5]+f[8], f[10]+f[13]+f[16]
        check(yes == record["tp"] and no == record["tn"], "Free decision totals")
        same(.5*(yes/pos+no/neg), record["strict_final"])


def diagnostic(records, n):
    for channel, ref in (("state", "geometry_rule"), ("vision", "margin_rule")):
        c = records["controls"][channel]
        bins = records["methods"][ref]["pattern"]
        check(c["total"] == 2*n and c["opposed"] == 2*sum(bins[i] for i in (1, 2, 5, 6)),
              "Incorrect conflict count")
        check(all(0 <= v <= 2*n for v in c.values()), "Impossible tool count")
        count = c["opposed"]
        left, right, both = (c[k+"_when_opposed"] for k in ("follow", "swap_follow", "both_follow"))
        check(max(0, left+right-count) <= both <= min(left, right) <= max(left, right) <= count,
              "Impossible swapped agreement")
        check(count-left-right+2*both == c["flip_when_opposed"] <= c["swap_flip"],
              "Inconsistent swapped answers")


def reference(panel, check_data, slots):
    n = slots*100
    p = check_data["terminal"]["successes"]
    check(panel["cases"] == n and panel["identical"] == check_data["terminal"]["duplicate_ends"],
          "Different episode sample")
    methods = panel["methods"]
    blocks = panel["blocks"]
    check(len(blocks) == slots*10 and combine(blocks) == methods, "Wrong per-start total")
    for b in blocks:
        check_counts(b, 10, sum(b["margin_rule"][:4]))
    assert_pair(methods["margin_rule"]["pattern"], check_data["terminal"]["results"]["locked"])
    check_counts({k: x["pattern"] for k, x in methods.items()}, n, p)
    for key, groups in panel["grouped"].items():
        check(len(groups) == {"appearance": 2, "policy": 5, "task": 10}[key], "Missing group")
        for label, counts in groups.items():
            check_counts(counts, n//len(groups), sum(counts["margin_rule"][:4]))
            if key == "task":
                sub = combine(blocks[slots*int(label):slots*(int(label)+1)])
                check(counts == {k: v["pattern"] for k, v in sub.items()}, "Task total")
        check(combine(list(groups.values())) == methods, "Missing subgroup")
    check_free(panel["unrestricted"], p, n-p)
    diagnostic(panel, n)
    for g, audit in panel["predicate_totals"].items():
        check(len(audit["by_task"]) == 10 and audit["n"] == n, "Missing snapshots")
        check([sum(k) for k in zip(*audit["by_task"], strict=True)] == audit["total"], "Task aggregation")
        check(audit["total"][0] == n*2, "Unexpected number of BDDL conditions")
        geom = summarize(panel["grouped"]["appearance"][g]["geometry_rule"])
        wrong = geom["early"] + geom["success"] - geom["tp"] + geom["fp"] + sum(geom["pattern"][6:])
        check(audit["total"][5] == wrong, "Simulator check did not reproduce")
    return methods


def verify_panel(d, net, tag, replay):
    new = tag == "h2"
    record = read("reserved" if new else "fixed-prefix")
    stats = reference(d, record, 2 if new else 6)
    run = d["run"]
    check(run["rows"] == 20*d["cases"], "Query count")
    env = run["environment"]
    check(env["shuffle"] == d["query_seal"] and tuple(env["checkpoint"]) == PINS[net], "Wrong run")
    check((d.get("improved") == passes(d)) if new else "improved" not in d, "Wrong decision")
    for a, b in COMPARE:
        data = d["paired"][a+"_minus_"+b]
        for axis in ("starts", "tasks"):
            for key, q in data[axis].items():
                def get(k):
                    r = stats[k]
                    if key in ("exact", "early"):
                        return r[key]/r["success"]
                    if key == "timeout_any":
                        return r[key]/r["timeout"]
                    return r[key]
                check_interval(q)
                same(q["point"], 100*(get(a)-get(b)))
    if replay:
        regenerated = intervals(d["blocks"])
        for name, vals in regenerated.items():
            for axis, content in vals.items():
                for k, value in content.items():
                    ref = d["paired"][name][axis][k]
                    check(ref["valid"] == value["valid"], "Valid draws")
                    for x, y in zip(ref["ci95"] or [], value["ci95"] or [], strict=True):
                        same(x, y)


def order_table(x):
    """Supplement after observing one model's negative bias. Never tune a cutoff."""
    both = [("qwen", "old"), ("qwen", "h2"), ("molmo", "old"), ("molmo", "h2")]
    lines = ["| Evidence | Qwen 506 | Qwen 168 | Molmo 506 | Molmo 168 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        cells = []
        for net, tag in both:
            counts = x["ordering"]["counts"][net][tag][arm]
            actual = x["studies"][net][tag]["methods"][arm]
            check(len(counts) == 8 and [sum(t) for t in counts] == actual["pattern"], "Answer counts")
            for i, triple in enumerate(counts):
                check(len(triple) == 3 and all(type(u) is int and u >= 0 for u in triple), "Ranks")
                if i % 4 in (1, 2):
                    same(triple[2 if i % 4 == 1 else 0], sum(triple))
            up = sum(t[2] for t in counts[:4])
            tie = sum(t[1] for t in counts[:4])
            same(counts[1][2], actual["exact"])
            cells.append(f"{up} / {tie}")
        lines.append(f"| {METHOD[arm]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def verify_supervisor(replay=False):
    x = read("supervision")
    for file, digest in x["public_code"].items():
        check(file in ("supervisor_inputs.py", "supervisor_runtime.py", "supervisor_stats.py",
                       "SUPERVISION_PLAN.md"), "Unexpected code")
        check(hashlib.sha256((ROOT/file).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest,
              "Changed public source")
    check("qwen" in x["studies"], "Primary comparison missing")
    doc = (ROOT/"SUPERVISION.md").read_text(encoding="utf-8")
    check(doc.count(order_table(x)) == 1, "Different margin order table")
    for net, studies in x["studies"].items():
        for tag in ("old", "h2"):
            panel = studies[tag]
            verify_panel(panel, net, tag, replay)
            check(doc.count(rows(panel)) == 1, "Changed supervision table")
            base = x["studies"]["qwen"][tag]
            for key in ("query_seal", "predicate_totals"):
                check(panel[key] == base[key], "Changed data between models")
    print("Tool comparison  Checked geometry, RGB, swapped and hidden inputs" +
          (" and paired intervals" if replay else ""))


if __name__ == "__main__":
    verify_supervisor()
