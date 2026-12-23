"""Check the paired history comparison from grouped counts, including the interaction."""
from __future__ import annotations

import hashlib
from pathlib import Path

from audit import ROOT, check, check_interval, read, same
import history_stats as hs
from verify_rating_tables import table, interval, pct


def totals(g):
    return dict(zip(hs.FIELDS, hs.counts(g), strict=True))


def history_tables(data):
    all_sets = data["subsets"]["all"]
    rows, estimates = [], []
    for k, label in (("native", "Grade 5"), ("expected", "Mean ≥4.5"), ("direct", "Question")):
        for history, short in (("rolling", "3 images"), ("late", "33 late"), ("broad", "33 full")):
            a = hs.counts(all_sets[k+"_"+history])
            _, _, exact, tp, tn, premature, bad, quiet = a
            rows.append([label, short, exact, tp, tn, premature, bad, quiet, pct(hs.calculation(a)["balanced"])])
    for k, label in (("alignment", "Full − late, grade 5"), ("direct", "Full − late, question"),
                     ("format", "Question − grade 5, full"), ("interaction", "Interaction"),
                     ("expected", "Full − late, mean")):
        cells = []
        for key in hs.STATS:
            effect = data["contrasts"][k][key]
            cells.append(f"{effect['point']*100:+.2f} " + interval(effect["starts"]["ci95"], 100, 2))
        estimates.append([label, *cells])
    return (
        table(["Rule", "History", "Exact", "TP", "TN", "Early yes", "Timeout alarm", "Quiet timeout", "Final BA"], rows),
        table(["Paired change in points", "Exact pair [95%]", "Final BA [95%]"], estimates),
    )


def check_sources(data):
    seal = data["seal"]
    check(seal["plan"] == hs.PLAN and seal["checked"] == 3600, "Input commitment changed")
    same(seal["queries"], 1200)
    same(seal["n"], 41*600)
    source = data["sources"]
    check(set(source) == {k for k in hs.KEYS if not k.startswith("expected")}, "Incorrect format set")
    for k, s in source.items():
        n = totals(data["subsets"]["all"][k])
        same(s["metadata_frames"], 4 if k.endswith("_rolling") else 34)
        same(sum(s["by_batch"].values()), 1200)
        h = s["histogram"]
        check(all(type(x) is int and x >= 0 for x in h), "Unexpected answer count")
        same(sum(h), 1200)
        grid = data["subsets"]["all"][k]
        pairs = zip(*grid.values(), strict=True)
        pooled = [[a+b for a, b in zip(left, right, strict=True)] for left, right in pairs]
        calls = [sum(row)+sum(col) for row, col in zip(pooled, zip(*pooled), strict=True)]
        if k.startswith("native"):
            same(len(h), 6)
            check([h[0], sum(h[1:5]), h[5]] == calls, "Grade totals disagree with binary calls")
        else:
            same(len(h), 5)
            check([sum(h[3:]), sum(h[:2]), h[2]] == calls, "Direct prompt totals disagree")
        same(n["n"], 600)


def check_partitions(data):
    overall = data["subsets"]["all"]
    check(set(overall) == set(hs.KEYS), "Rule missing")
    for k, g in overall.items():
        n = totals(g)
        same(n["success"], 506)
        same(n["n"], 600)
        flat = hs.flatten(g)
        for group, size in (("model/", 5), ("task/", 10), ("suite/", 2)):
            groups = [r[k] for name, r in data["subsets"].items() if name.startswith(group)]
            same(len(groups), size)
            for item in groups:
                check(set(item) == {"successful", "timeout"}, "Missing outcome")
                for matrix in item.values():
                    check(len(matrix) == 3 and all(len(row) == 3 for row in matrix), "Missing response")
                check(all(type(x) is int and x >= 0 for x in hs.flatten(item)), "Negative count")
                same(sum(hs.flatten(item)), 600//size)
            check([sum(row) for row in zip(*map(hs.flatten, groups))] == flat, "Incomplete partition")
        b = data["blocks"][k]
        same(len(b), 60)
        for i, row in enumerate(b):
            count, pos, ex, tp, tn, early, alarm, quiet = row
            check(all(type(z) is int and z >= 0 for z in row), "Start count")
            same(count, 10)
            check(ex <= tp <= pos <= count and early+ex <= pos, "Success accounting")
            check(quiet <= tn <= count-pos and alarm+quiet <= count-pos, "Timeout accounting")
            if i % 6 == 0:
                task = data["subsets"][f"task/{i//6}"][k]
                check([sum(q) for q in zip(*b[i:i+6])] == hs.counts(task), "Task aggregation")
        check([sum(q) for q in zip(*b)] == hs.counts(g), "Start aggregation")
        if k.startswith("direct"):
            continue
        a = data["ordering"][k]
        same(a["up"]+a["down"]+a["equal"]+a["unresolved"], 506)
        same(a["credit"], (a["up"]+.5*(a["equal"]+a["unresolved"]))/506)
        check(n["exact"] <= a["up"], "Exact transition without higher grade")


def verify_changes(data):
    by = data["subsets"]["all"]
    for label, (left, right) in hs.PAIRS.items():
        a, b = totals(by[left]), totals(by[right])
        fields = data["flips"][label]
        check(set(fields) == set(hs.FIELDS[2:]), "Missing paired flip count")
        for k, (neither, gain, loss, both) in fields.items():
            same(gain+both, a[k])
            same(loss+both, b[k])
            same(neither+gain+loss+both, 94 if k in ("tn", "two_no", "timeout_any") else 506)
    base = {k: hs.calculation(hs.counts(g)) for k, g in by.items()}
    for metric in hs.STATS:
        deltas = hs.difference({k: s[metric] for k, s in base.items()})
        for name, delta in deltas.items():
            result = data["contrasts"][name][metric]
            same(delta, result["point"])
            for tag in ("starts", "tasks"):
                check_interval(result[tag])
                if name == "alignment":
                    lo, hi = result[tag]["ci975"]
                    check(lo <= result[tag]["ci95"][0] <= result[tag]["ci95"][1] <= hi, "Confidence levels")


def compare(x, y):
    if isinstance(x, dict):
        check(set(x) == set(y), "Missing resample field")
        for name in x:
            compare(x[name], y[name])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            compare(a, b)
    else:
        same(x, y)


def verify_history(replay=False):
    data = read("history")
    source = Path(__file__).with_name("history_stats.py").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(source).hexdigest() == data["calculations"], "History estimator changed")
    check(tuple(data["fields"]) == hs.FIELDS and data["seed"] == hs.SEED, "Changed inputs")
    same(data["repeats"], 10000)
    check_sources(data)
    check_partitions(data)
    verify_changes(data)
    records = read("native-transfer")
    check(data["sources"]["native_rolling"]["records"] == read("alignment-grades")["calls"], "Rolling grade file")
    for k, m in (("native_rolling", "greedy"), ("expected_rolling", "expectation")):
        g = data["subsets"]["all"][k]
        check(g["successful"] == records["successful"][m]["both"]["matrix"], "Rolling successes")
        check(g["timeout"] == records["timeouts"][m]["pred"]["matrix"], "Rolling timeouts")
    doc = (ROOT / "PRETRAINED.md").read_text(encoding="utf-8")
    for text in history_tables(data):
        check(doc.count(text) == 1, "Update history table")
    if replay:
        compare(hs.resample(data["blocks"]), data["contrasts"])
    print("History          All six prompt and window combinations checked", "(resampled)" if replay else "")


if __name__ == "__main__":
    verify_history()
