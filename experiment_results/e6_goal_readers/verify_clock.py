"""Offline replay of paired clock arithmetic from anonymous totals."""
from __future__ import annotations

import hashlib
from audit import ROOT, check, read, same, check_interval
from clock_statistics import ARMS, DIRECTION, totals, paired, table


def sensor_check(sensor, original, count):
    check(0 < sensor["timestep"] <= .02, "Implausible timestep")
    fields = ("components", "decimal", "sim", "rule", "diff", "sim_full", "rule_full",
              "diff_full", "exceed", "n")
    for k in ("forward", "cached"):
        block = sensor[k]
        s = block["total"]
        check(s["n"] == count and s["components"] == 2*count, "Different snapshots")
        check(0 <= s["exceed"] <= count and 0 <= s["decimal"] <= count, "Coordinate totals")
        check((s["max_m"] > 1e-6) == (s["exceed"] > 0), "Coordinate unit mismatch")
        for name, expected in (("instants", 2), ("tasks", 10)):
            sub = block[name]
            check(len(sub) == expected, "Missing partitions")
            for b in sub:
                check(0 <= b["mean_m"] <= b["max_m"] and b["n"]*expected == count,
                      "Bad error or count")
                for op in ("sim", "rule", "diff"):
                    check(0 <= b[op+"_full"] <= b[op] <= b["components"], "Impossible condition count")
            check(all(sum(b[key] for b in sub) == s[key] for key in fields), "Totals do not sum")
            same(max(b["max_m"] for b in sub), s["max_m"])
            same(sum(b["mean_m"] for b in sub)/expected, s["mean_m"], 1e-14)
    base = sensor["forward"]["total"]
    check([base[k] for k in ("components", "sim", "rule", "diff", "sim_full", "rule_full", "diff_full")]
          == original["total"], "Different forward pass")


def verify_clock(replay=False):
    x = read("measurement-clock")
    original = read("supervision")["studies"]
    check(original.keys() == x["studies"].keys(), "Missing model")
    for f, h in x["public_code"].items():
        check(f in {"measurement_clock.py", "clock_statistics.py", "PHYSICS_PLAN.md"}, "Unexpected file")
        check(hashlib.sha256((ROOT/f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h, "Clock code")
    for k, output in x["studies"].items():
        for tag, p in output.items():
            primary = original[k][tag]
            n = primary["cases"]
            check(p["metadata"]["run"]["checkpoint"] == primary["run"]["environment"]["checkpoint"],
                  "Missing checkpoint match")
            check(p["metadata"]["rows"] == 16*n and p["metadata"]["run"]["shuffle"] == p["seal"],
                  "Missing responses")
            check(set(p["sensors"]) == {"idb", "ood"} and set(p["results"]) == set(ARMS), "Missing arm")
            check(p["sensors"] == x["studies"]["qwen"][tag]["sensors"], "Different sensors")
            for g, sensor in p["sensors"].items():
                sensor_check(sensor, primary["predicate_totals"][g], n)
            for a, z in p["results"].items():
                counts = totals(z["blocks"])
                check(counts == z["conditions"] and counts["main"] == primary["methods"][a], "Different baseline")
                for group, ref in zip(z["blocks"], primary["blocks"], strict=True):
                    check(group[0] == ref[a], "Changed primary start")
                    check(all(sum(b) == 10 and sum(b[:4]) == sum(group[0][:4]) for b in group),
                          "Incorrect denominator")
                cc = z["paired_inputs"]
                check(cc["all"] == cc["same"]+cc["changed"] == 2*n, "Changed prompts")
                for v in ("same", "changed"):
                    check(cc[v+"_gain"]+cc[v+"_loss"] == cc[v+"_flip"] <= cc[v], "Unmatched changes")
                def correct(t):
                    return t["success"]-t["early"]+t["tp"]+2*t["timeout"]-t["fp"]-sum(t["pattern"][6:])
                check(correct(counts["cached"])-correct(counts["repeat"]) ==
                      sum(cc[h+"_gain"]-cc[h+"_loss"] for h in ("same", "changed")), "Change balance")
                fresh = paired(z["blocks"]) if replay else {}
                for contrast in ("cached_minus_repeat", "repeat_minus_main"):
                    plus, minus = (counts[m] for m in contrast.split("_minus_"))
                    for scope in ("starts", "tasks"):
                        for name in DIRECTION:
                            def score(v):
                                if name in ("exact", "early"):
                                    return v[name]/v["success"]
                                if name == "timeout_any":
                                    return v[name]/v["timeout"]
                                return v[name]
                            val = z["intervals"][contrast][scope][name]
                            check_interval(val)
                            same(val["point"], 100*(score(plus)-score(minus)))
                            if replay:
                                other = fresh[contrast][scope][name]
                                check(val["valid"] == other["valid"], "Valid draws")
                                for left, right in zip(val["ci95"] or [], other["ci95"] or [], strict=True):
                                    same(left, right)
    page = (ROOT/"PHYSICS.md").read_text(encoding="utf-8")
    check(page.count(table(x["studies"])) == 1, "Clock comparison changed")
    print("Contact timing   Checked both clocks and the matched duplicate pass" +
          (" and intervals" if replay else ""))


if __name__ == "__main__":
    verify_clock()
