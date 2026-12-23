"""Audit the timing decomposition and its two negative comparisons."""
from __future__ import annotations

from audit import check, check_fields, check_interval, ratio, read, same


def threshold_check(entry, cut):
    n = entry["n"]
    y = entry["success"]
    d = entry["order"]
    same(sum(d.values()), y)
    up = d["early"] + d["late"] + d["correct"]
    same(entry["ordering"], ratio(up + .5 * d["ties"], y))
    same(d["correct"], entry["fixed"]["correct"])
    same(entry["fixed"]["shift"], 0)
    same(entry["dev_shift"]["shift"], cut)
    for name in ("fixed", "dev_shift"):
        z = entry[name]
        check(0 <= z["timeout"] <= n - y and 0 <= z["early"] <= n, "Invalid false alarms")
        check(0 <= z["clean"] <= z["correct"] <= z["hit"] <= y, "Impossible exact counts")
        check(z["correct"] + z["premature"] <= y, "Incompatible pre- and post-step totals")
        check(z["correct"] <= entry["optimistic"] <= entry["optimistic_by_task"] <= up,
              "A threshold cannot reverse order")


def calibration():
    q = read("onset")
    dev = q["development"]
    check_fields(dev, {"n": 259, "success": 230, "selection": read("selection")["sha256"]})
    for name in ("selected", "v01"):
        group = dev[name]
        values = group["candidates"]
        check([r["shift"] for r in values] == [i / 8 for i in range(-24, 25)], "Grid mismatch")
        keys = ("early", "premature", "timeout")
        feasible = (r for r in values if all(r[k] <= values[24][k] for k in keys))
        best = min(feasible, key=lambda r: (-r["correct"], abs(r["shift"]), -r["shift"]))
        same(best["shift"], group["cut"])
        for tag in ("retrospective", "prospective"):
            details = read(tag)
            record = q[tag]["arms"][name]
            same(record["n"], details["cases"])
            same(record["success"], details["success"])
            check(q[tag]["plan"] == dev["plan"], "Different analysis plan")
            compare = details["terminal"]["real_endpoints"][name]
            base = record["fixed"]
            check_fields(base, {"correct": compare["last_step_on_success"]["correct_both"],
                                "early": compare["early_grid_any"], "clean": compare["clean_detection"]})
            threshold_check(record, group["cut"])
        parts = q["prospective"]["groups"]
        for rec in parts.values():
            threshold_check(rec[name], group["cut"])
        for axis in ("task", "model", "suite"):
            blocks = [r[name] for k, r in parts.items() if k.startswith(axis + "/")]
            for term in ("n", "success"):
                same(sum(z[term] for z in blocks), record[term])
            for event in record["order"]:
                same(sum(z["order"][event] for z in blocks), record["order"][event])
            if axis == "task":
                same(sum(z["optimistic"] for z in blocks), record["optimistic_by_task"])
    x = q["prospective"]
    a, b = (x["arms"][name] for name in ("selected", "v01"))
    total = a["success"]
    effect = {
        "ordered": a["ordering"], "ordered_v01": b["ordering"],
        "order_gain": a["ordering"] - b["ordering"],
        "exact_gain": (a["fixed"]["correct"] - b["fixed"]["correct"]) / total,
        "shift_gain": (a["dev_shift"]["correct"] - a["fixed"]["correct"]) / total,
    }
    for item, value in effect.items():
        ref = x["intervals"][item]
        same(ref["value"], value)
        same(ref["n"], total)
        check_interval(ref)
    print(f"Exact timing     {a['fixed']['correct']}/{total}, best fixed-score cutoff could get {a['optimistic']}")


def rank(summary, n):
    check(min(summary.values()) >= 0, "Negative rank count")
    same(sum(summary.values()), n)
    return (summary["up"] + .5 * summary["tie"]) / n


def verify_pair(piece):
    n = piece["n"]
    if not n:
        return
    v = piece["mean"]
    for tag in ("single", "empty"):
        x = piece["sign"][tag]

        def val(label):
            return v[f"{tag}_{label}"]

        same(val("prior_sign"), rank(x["prior"], 7 * n))
        same(val("last_sign"), rank(x["last"], n))
        same(val("rise_rank"), rank(x["compare"], 7 * n))
        rank(x["first_order"], 8 * n)
        same(val("sign_gain"), val("last_sign") - val("prior_sign"))
        same(val("relative_pixel"), val("rise_rank") - v["pixel_rank"])
        same(val("top_gain"), val("rise_top") - v["pixel_top"])
        check(0 <= val("rise_top") <= val("rise_rank") <= 1, "Impossible ordering")
        same(x["early"] + x["alone"], x["any"])
        check(0 <= x["alone"] <= x["positive"] <= x["any"] <= n, "Inconsistent positives")
    if "ci" in piece:
        for name in v:
            check_interval(piece["ci"][name])


def verify_ramp():
    q = read("approach")
    for tag, n in (("retrospective", 100), ("prospective", 600)):
        b = q[tag]
        y = read(tag)["success"]
        same(b["n"], n)
        check_fields(b["check"], {"n": 2 * n})
        check(b["check"]["disagree"] <= .05 * 2 * n, "Precision check")
        for name, size in (("success", y), ("timeout", n - y)):
            z = b["results"][name]
            same(z["n"], size)
            verify_pair(z)
            if tag == "retrospective":
                continue
            for prefix in ("model/", "suite/"):
                members = [v[name] for k, v in b["groups"].items() if k.startswith(prefix) and v[name]["n"]]
                same(sum(a["n"] for a in members), size)
                for a in members:
                    verify_pair(a)
                for field, value in z["mean"].items():
                    same(sum(a["mean"][field] * a["n"] for a in members) / size, value)
    print("Approach         Scored every adjacent comparison in the last nine real photographs")
