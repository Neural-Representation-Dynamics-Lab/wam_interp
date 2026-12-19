"""Cross-check recorded outcome transfers from WorldFailBench."""
from __future__ import annotations

import hashlib
from pathlib import Path

from audit import check, check_fields, counts, ratio, read, same
from verify_controls import combine, walk


def validate_methods(block, true_total, n):
    for name, sub in block.items():
        c = counts(sub["overall"])
        same(c.pos, true_total)
        same(c.n, n)
        strict = (c.tp / c.pos + c.tn / c.neg) / 2
        same(strict, sub["strict_ba"])
        for field, size in [("by_side", 2), ("by_task", 5), ("by_dimension", 3)]:
            parts = sub[field]
            same(len(parts), size)
            check(combine(counts(g) for g in parts.values()) == c, f"{field} mismatch")
        tasks = sub["by_task"]
        same(sum(a["bounds_ba"][0] for a in tasks.values()) / 5, sub["equal_task_ba"])
        for task in tasks:
            a = combine(counts(v) for k, v in tasks.items() if k != task)
            same(a.report()["bounds_ba"][0], sub["leave_task_out"][task])
        if "within_side" in sub:
            s = sub["within_side"]
            same(s["n"], s["wins"] + s["ties"] + s["losses"])
            same(s["equal_pair"], ratio(s["wins"] + .5 * s["ties"], s["n"]))
            check(0 <= s["eligible_sides"] <= 120, "Unexpected number of variants")
        hi, lo = [counts(sub["by_side"][k]) for k in ("high", "low")]
        same(hi.n, 600)
        same(lo.n, 600)
        d = sub["boundary"]
        same(d["pairs"], 60)
        same(d["observed_mean"], (hi.pos - lo.pos) / 600)
        gap = hi.tp + hi.fp - lo.tp - lo.fp
        same(d["estimated_mean"][0], (gap - lo.unknown_neg - lo.unknown_pos) / 600)
        same(d["estimated_mean"][1], (gap + hi.unknown_pos + hi.unknown_neg) / 600)
        check(0 <= d["guaranteed_positive"] <= d["possible_positive"] <= 60, "Impossible paired bounds")
        if not (c.unknown_pos or c.unknown_neg):
            same(d["guaranteed_positive"] + d["guaranteed_equal"] + d["guaranteed_reversed"], 60)
        r = sub["deduplicated"]
        (an, tn, fp), (ap, fn, tp) = r["table"]
        same(an + tn + fp + ap + fn + tp, 1103, 1e-8)
        same(r["strict_ba"], .5 * (tn / (an + tn + fp) + tp / (ap + fn + tp)))


def verify_world():
    info = read("external-outcomes")
    walk(info)
    check_fields(info, {"videos": 1200, "tasks": 5, "sides": 120, "pairs": 60})
    file = Path(__file__).with_name("world_data.py")
    code = file.read_bytes().replace(b"\r\n", b"\n")
    check(info["program"] == hashlib.sha256(code).hexdigest(), "Archive reader changed")
    same(info["mixtures"]["video"]["unique"], 1103)
    check(info["selection"] == read("selection")["chosen"], "Reader changed")
    methods = info["methods"]
    validate_methods(methods, info["positive"], info["videos"])
    for tag, c in info["contrasts"].items():
        same(c["ba_difference"], methods["selected"]["strict_ba"] - methods[tag]["strict_ba"])
        for key in ("n", "both", "wins", "losses", "neither"):
            same(c["pooled"][key], c["neg"][key] + c["pos"][key])
        for z in ("pooled", "neg", "pos"):
            a = c[z]
            same(a["n"], a["both"] + a["wins"] + a["losses"] + a["neither"])
            same(a["difference_pp"], 100 * (a["wins"] - a["losses"]) / a["n"])
        same(c["ba_difference"] * 100, (c["neg"]["difference_pp"] + c["pos"]["difference_pp"]) / 2)
    print(f"External videos  1,200 episodes, strict balanced accuracy {methods['selected']['strict_ba']:.4f}")


def verify_native():
    data = read("video-outcomes")
    walk(data)
    same(data["unique"], 1103)
    same(data["videos"], 1200)
    q = data["eligibility"]
    same(q["expectation"] - q["greedy"], q["difference"])
    validate_methods(data["methods"], read("external-outcomes")["positive"], data["videos"])
    for k, bounds in zip(("greedy", "expectation"), q["bounds"], strict=True):
        check(bounds[0] <= q[k] <= bounds[1], "Rating outside bounds")
        if not q["missing"]:
            same(data["methods"][k]["within_side"]["equal_side"], q[k])
    print(f"Native score     {q['variants']} mixed variants, ordering change {q['difference']:+.4f}")
