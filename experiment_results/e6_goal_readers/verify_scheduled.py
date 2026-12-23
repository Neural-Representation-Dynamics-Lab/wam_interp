"""Did a rule tuned on endings also work when applied on the regular planning clock?"""
from __future__ import annotations

from audit import ROOT, check, check_fields, read, same
from stop_rule import measure
from verify_rating_tables import pct, table

STREAMS = ("real", "codec", "vs_execution")


def audit_row(d):
    for mode in ("forced", "selective"):
        q = d[mode]
        p, n = q["positive"], q["negative"]
        same(q["tp"]+q["fn"]+q["unknown_positive"], p)
        same(q["tn"]+q["fp"]+q["unknown_negative"], n)
        check(min(q[k] for k in ("tp", "tn", "fp", "fn", "unknown_positive", "unknown_negative")) >= 0,
              "Negative schedule count")
        if p and n:
            check_fields(q, measure(q))
        if mode == "forced":
            same(q["unknown_positive"]+q["unknown_negative"], 0)
        same(q["tp"]+q["fp"], d["positive_calls"])
        same(q["tp"]/d["positive_calls"] if d["positive_calls"] else None, d["precision"])
    check(0 <= d["alerted_timeout"] <= d["timed_out"] <= d["episodes"], "Unaccounted timeout")
    check(d["alerted_timeout"] <= d["early"] <= d["any_call"] <= d["episodes"], "Early calls")
    check(d["any_call"] <= d["positive_calls"] and d["early"] <= d["forced"]["fp"], "Impossible episode total")


def schedule_table(data):
    rows = []
    for key, name in (("development", "Earlier"), ("held", "New")):
        if key not in data:
            continue
        for stream, label in zip(STREAMS, ("Camera", "Codec", "Forecast"), strict=True):
            d = data[key]["streams"][stream]
            r = d["forced"]
            denom = d["episodes"]
            rows.append([name, label, f"{r['tp']}/{r['positive']}", f"{r['fp']}/{r['negative']}",
                         pct(d["precision"]), f"{d['early']}/{denom}",
                         f"{d['alerted_timeout']}/{d['timed_out']}"])
    return table(["Panel", "View", "Hits", "Other yes", "Precision", "Early", "Alert on timeout"], rows)


def audit_sample(s, sample):
    n = s["episodes"]
    same(n, sample["positive"] + sample["negative"])
    same(s["success"], sample["positive"])
    a, r = s["agreement"], s["sensitivity"]
    same(r["shared"], a["shared"])
    same(r["shared"], a["pixel_matches"])
    same(r["changed_selective"], a["different"])
    if a["shared"]:
        check(r["largest_disagreement"] <= a["delta"] <= .0001, "Mismatched stop scores")
    check(r["changed_binary"] <= r["near"]["real_positive_above"], "Unexpected positive change")
    check(r["boundary_negative"] <= r["changed_selective"], "Inconsistent decision changes")
    check(set(s["streams"]) == set(STREAMS), "Views missing")
    for row in s["streams"].values():
        audit_row(row)
        same(row["episodes"], n)
        same(row["timed_out"], n-s["success"])
        same(row["forced"]["positive"], a["shared"])
        same(row["forced"]["negative"], s["steps"]-a["shared"])
        same(len(row["policies"]), 5)
        splits = list(row["policies"].values())
        for sub in splits:
            audit_row(sub)
            same(sub["episodes"], n/5)
        for k in ("episodes", "timed_out", "positive_calls", "early", "any_call", "alerted_timeout"):
            same(sum(t[k] for t in splits), row[k])
        for mode in ("forced", "selective"):
            for k in ("tp", "tn", "fp", "fn", "positive", "negative", "unknown_positive", "unknown_negative"):
                same(sum(t[mode][k] for t in splits), row[mode][k])


def verify_scheduled():
    data = read("grid-endings")
    control = read("stopping")
    check(data["study"]["calibration"] == control["conservative"]["decision"], "Changed decision")
    check(data["study"]["inputs"] == control["conservative"]["config"]["choice"], "Changed implementation")
    for key in ("development", "held"):
        audit_sample(data[key], control[key]["methods"]["rise"])
    before = data["development"]
    same(before["steps"], 16432)
    same(before["agreement"]["shared"], 39)
    check((ROOT/"ENDINGS.md").read_text(encoding="utf-8").count(schedule_table(data)) == 1,
          "Schedule readout differs from counts")
    print("Routine windows  Checked clocks, views, policies, abstentions and false alarms")


if __name__ == "__main__":
    verify_scheduled()
