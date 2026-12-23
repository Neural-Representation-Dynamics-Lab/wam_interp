"""Check denominators, partitions, controls and reported prediction contrasts."""
from __future__ import annotations

from audit import check, check_fields, read, same
from verify_controls import POLICIES

FULL = "tree_all"
BASE = "tree_motion"


def check_uncertainty(v):
    if v is None:
        return
    same(v["resamples"], 10000)
    check(0 <= v["usable"] <= v["resamples"], "Incorrect usable draws")
    if v["ci95"] is None:
        check(v["usable"] <= 9500, "Missing bounds")
    else:
        check(v["ci95"][0] <= v["ci95"][1] and v["usable"] > 9500, "Incorrect bounds")


def risk(v):
    if not v["n"]:
        return
    check(v["positive"] <= v["n"] and v["episodes_with_changes"] <= v["cases"], "Bad counts")
    for name, row in v["methods"].items():
        check(0 <= row["brier"] <= 1 and 0 <= row["errors"] <= v["n"], "Invalid risk")
        if not v["positive"]:
            same(row["ap"], None)
        else:
            check(0 <= row["ap"] <= 1, "Invalid average precision")
    same(v["methods"]["no_change"]["errors"], v["positive"])
    for k, comp in v["change"].items():
        same(comp["delta"], v["methods"][FULL][k] - v["methods"][BASE][k])
        check_uncertainty(comp["bootstrap"])


def partition(v, parts):
    parts = [p for p in parts if p["n"]]
    same(sum(p["n"] for p in parts), v["n"])
    if v["n"]:
        same(sum(p["positive"] for p in parts), v["positive"])
        for name, row in v["methods"].items():
            same(sum(p["methods"][name]["errors"] for p in parts), row["errors"])
            same(sum(p["n"] * p["methods"][name]["brier"] for p in parts) / v["n"], row["brier"])


def choices(q):
    if not q or not q["n"]:
        return
    for name, method in q["methods"].items():
        same(q["n"], method["n"])
        for v in (method, *method["side"]):
            same(v["n"], v["wins"] + v["losses"] + v["ties"])
            same(v["rate"], (v["wins"] + .5 * v["ties"]) / v["n"] if v["n"] else None)
        for entry in ("n", "wins", "losses", "ties"):
            same(method[entry], sum(c[entry] for c in method["side"]))
    a, b = q["methods"][FULL], q["methods"][BASE]
    same(q["delta"], a["rate"] - b["rate"])
    if q["both"]:
        same(q["balanced_change"], a["task_balance"] - b["task_balance"])
    else:
        same(q["balanced_change"], None)
    check_uncertainty(q["uncertainty"])
    check_uncertainty(q["balanced_interval"])


def verify_prediction(label):
    r = read("prediction-" + label)
    proof = r["proof"]
    check(proof["checked"] > 0, "Missing command checks")
    same(proof["isolated"], 20)
    if label == "previous":
        check(proof["peak_drift"] < 1e-9 and proof["values"] > 0, "Reproduction failed")
    else:
        prev = read("prediction-previous")
        for k in ("arms_hash", "procedure"):
            check(proof[k] == prev["proof"][k], "Different prediction procedure")
    check(proof["arms_hash"] == "47670d22ab428abe06aea81e1bb416c9641a1b9e27adf4783ab61cdcec844e1a",
          "Unexpected prior model lock")
    groups = r["groups"]
    for name, group in groups.items():
        for phase in ("all", "observed", "absorbed", "complete", "any"):
            risk(group[phase])
        partition(group["all"], [group["observed"], group["absorbed"]])
        check(group["complete"]["n"] <= group["observed"]["n"], "Too many complete windows")
        same(group["all"]["n"], group["any"]["n"])
        choices(group["within_plan"])
    for phase in ("all", "observed", "absorbed", "complete", "any"):
        partition(groups["all"][phase], [groups[p][phase] for p in POLICIES])
        partition(groups["all"][phase], [groups[p][phase] for p in ("transfer", "earlier")])
        for pair in (("openwam", "lingbot_va"), ("transfer/idb", "transfer/ood")):
            partition(groups["transfer"][phase], [groups[k][phase] for k in pair])
    eligible = [v for k, v in r["counts"].items() if k != "censored"]
    check_fields(groups["all"]["all"], {"n": sum(v["n"] for v in eligible),
                                         "positive": sum(v["changes"] for v in eligible)})
    for p in ("openwam", "lingbot_va"):
        z = groups[p]["all"]["change"]
        check(r["checks"][p] == (z["ap"]["delta"] > 0 and z["brier"]["delta"] < 0), "Wrong replication flag")
    a = groups["transfer"]["all"]
    print(f"Model transfer   {label}, {a['positive']}/{a['n']} changes, AP difference {a['change']['ap']['delta']:+.5f}")


def motion_math(summary):
    if not summary["episodes"]:
        return
    from audit import check_interval
    for q in summary.get("intervals", {}).values():
        check_interval(q)
    for v in (summary["values"], *summary.get("task_means", {}).values()):
        for dest, a, b in [
            ("adv", "lookup", "forecast"), ("local_gain", "lookup", "local_forecast"),
            ("local_fit", "fitted", "local_forecast"), ("tracker_gap", "forecast", "tracked"),
            ("tracker_cost", "forecast", "tracker"), ("local_cost", "local_forecast", "local_real"),
            ("temporal", "reversed", "local_forecast"), ("opening_gain", "first_only", "local_forecast"),
            ("closing_gain", "last_only", "local_forecast"), ("near_gain", "adjacent", "local_forecast"),
        ]:
            if dest in v:
                same(v[dest], v[a] - v[b])
        for prefix in ("lookup", "forecast", "tracker", "adv", "local"):
            key = "local_forecast" if prefix == "local" else prefix
            same(v[key], .5 * (v[prefix + "4"] + v[prefix + "8"]))
    if "task_means" in summary:
        tasks = list(summary["task_means"].values())
        same(len(tasks), summary["tasks"])
        for key, x in summary["values"].items():
            same(sum(t[key] for t in tasks) / len(tasks), x)


def verify_motion():
    earlier = read("motion-replay")
    repeat = read("motion-replication")
    a, b = earlier["audit"], repeat["audit"]
    for field in ("reader", "protocol", "tracker"):
        check(a[field] == b[field], "Different motion measurement")
    check(a["version"] == b["previous_version"] and a["version"] != b["version"],
          "Reference draw validation revision missing")
    plan = b["alignment"]
    check(plan["previous"] == 1 and plan["draw"] == 3 and plan["slots"] == [1, 2],
          "Wrong donor plan")
    same(plan["replayed"], a["cases"])
    same(plan["measurements"], a["checks"])
    same(plan["rows"], earlier["panels"]["all/all"]["total"])
    check(plan["exact"] and plan["drift"] <= 1e-5, "Corrected replay did not reproduce the prior calculation")
    check(a["checks"] > 0 and max(a["max_error"], a["second_drift"]) <= 1e-5, "Motion replay failed")
    for stage, expected in [(earlier, 100), (repeat, 600)]:
        audit = stage["audit"]
        same(audit["cases"], expected)
        same(audit["probes"], 10)
        check(audit["max_pair"] <= .1 and audit["max_mean"] <= .002, "Batch discrepancy")
        for label, group in stage["panels"].items():
            same(group["total"], sum(group["order"].values()))
            same(group["total"], group["changes"] + group["stable"])
            check(0 <= group["kept"] <= group["total"], "Impossible retention")
            same(group["empty"] + group["selected"]["episodes"], group["all"]["episodes"])
            same(group["selected"]["episodes"], group["common"]["episodes"])
            for arm in ("all", "selected", "common", "difference"):
                motion_math(group[arm])
            if group["selected"]["episodes"]:
                for k, v in group["difference"]["values"].items():
                    same(v, group["selected"]["values"][k] - group["common"]["values"][k])
            if "subgroups" in group:
                for g in group["subgroups"].values():
                    motion_math(g["summary"])
                same(group["subgroups"]["changed"]["total"], group["changes"])
                same(group["subgroups"]["stable"]["total"], group["stable"])
    p = repeat["panels"]
    all_ = p["all/all"]
    same(all_["all"]["episodes"], 600)
    same(all_["total"], read("prospective")["grids"] - 600)
    for label in (*POLICIES, "ordinary", "diagnostic", "all"):
        for k in ["kept", "total", "stable", "changes"]:
            same(p[label + "/all"][k], sum(p[label + "/" + d][k] for d in ("idb", "ood")))
        for k, v in p[label + "/all"]["all"]["values"].items():
            same(v, .5 * sum(p[label + "/" + d]["all"]["values"][k] for d in ("idb", "ood")))
    for k, v in all_["all"]["values"].items():
        same(v, sum(p[label + "/all"]["all"]["values"][k] for label in POLICIES) / 5)
        same(v, .6 * p["ordinary/all"]["all"]["values"][k] + .4 * p["diagnostic/all"]["all"]["values"][k])
    print(f'Motion           {all_["total"]:,} complete later windows, {all_["kept"]:,} pass filter')
