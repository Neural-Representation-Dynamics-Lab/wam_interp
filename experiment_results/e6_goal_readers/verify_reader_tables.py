"""Verify the displayed model comparisons against full-precision totals."""
from __future__ import annotations

from audit import read
from verify_tables import tables, verify


def verify_adapted():
    screen, ratings, near, near_ratings, bench = tables("PRETRAINED.md")[:5]
    a = read("screen")
    dev = a["development"]
    models = ("molmo", "judge", "floraq4", "qwen")
    methods = ["two_of_three", "committee", *[dev["per_model"][k] for k in models], "majority"]
    for k, row in zip(methods, screen, strict=True):
        rep = a["results"]["real"]
        m = rep["spatial"][k]
        d = [dev["summary"][k]["both"]] if k in dev["summary"] else []
        verify(row, *d, m["both"], m["fp"], m["fn"], a["results"]["rt"]["spatial"][k]["both"],
               rep["stove"][k]["both"])
    b = read("transitions")
    for k, r, s in zip(("atlas", "dense", "floraq4", "judge"), ratings, near_ratings, strict=True):
        methods = a["reward"][k]
        order = ("ordered", "ties", "reversed")
        verify(r, *(methods[v]["spatial"][t] for v in ("real", "rt") for t in order))
        t = b["reward"][k]
        verify(s, *(t[m] for m in order), *(t["thresholds"][x]["both"] for x in ("0.5", "0.8", "1.0")))
    old = read("restored")["methods"]
    for k, row in zip(("v01", "selected", *models), near, strict=True):
        t = old[k]["near"] if k in old else b["readers"][k]
        verify(row, t["ordinary"]["both"], t["covered"]["both"], t["erased_difference"],
               t["flipped"], t["both_right"], t["common_basket_right"])
    cases = read("public-readers")["methods"]
    tags = [m+"-external-adapted" for m in models] + [
        "atlas-external-reward", "dense-external-reward", "floraq4-external-reward", "judge-external-native",
    ]
    for k, r in zip(tags, bench, strict=True):
        t = cases[k]
        correct = [t["ordinal"]["correct"]] if "ordinal" in t else []
        verify(r, *correct, t["ranking"]["available"], t["ranking"]["auc_full"])


def verify_relative():
    ordinary, shifted, both, budgets = tables("CHANGE.md")
    report = read("reading-limits")
    for cost, row in zip((0, 2, 3, 4, 25, 245, report["counts"][0]), budgets, strict=True):
        limits = report["rt"]["one_budget"] if cost == 245 else report["total"][str(cost)]
        data = [limits[name] for name in ("disagreements", "hits", "f1")]
        if cost == 0:
            verify(row, *(v[0] for v in data))
        else:
            verify(row, *(x for v in data for x in v))
    views = read("relative-reader")["summary"]["new"]["views"]
    real = views["real"]
    methods = ["persistence", "vote", "locked", "anchored", "endpoint", "differences", "temporal", "temporal_strict"]
    for k, row in zip(methods, ordinary, strict=True):
        t = real["overall"][k]
        verify(row, t["tp"], t["fp"], t["missed"], t["errors"], t["f1"])
    for k, row in zip(("suite/idb", "suite/ood", "appearance/Background Textures",
                       "appearance/Camera Viewpoints", "appearance/Light Conditions"), shifted, strict=True):
        group = real["groups"][k]
        v = group["temporal"]
        verify(row, v["events"], v["tp"], group["anchored"]["fp"], v["fp"], v["f1"])
    for k, row in zip(("real", "rt", "imag"), both, strict=True):
        v = views[k]["overall"]
        t = v["temporal"]
        ref = views[k]["boot"]["start"]
        verify(row, t["tp"], t["fp"], t["errors"], t["f1"], *ref["level"]["temporal"]["f1"]["ci95"],
               t["f1"]-v["anchored"]["f1"], *ref["changes"]["anchored"]["f1"]["ci95"])
    history = tables("HELD.md")[0]
    answers = read("fixed-prefix")["terminal"]["results"]
    for k, row in zip(("persistence", "single", "locked", "anchored", "endpoint", "differences",
                       "temporal", "temporal_strict"), history, strict=True):
        q = answers[k]
        verify(row, *(q["success"][field] for field in ("correct_both", "both_no", "both_yes", "reversed")),
               q["timeout"]["both_no"])


def verify_elapsed():
    times, answers = tables("SPEED.md")[:2]
    data = read("timing")
    for (k, b), row in zip((("judge", "12"), ("qwen", "12"), ("judge", "1"), ("qwen", "1")),
                            times, strict=True):
        t = data[k][b]
        verify(row, int(b), t["n"], t["v01"]["mean_per_query_ms"], t[k]["mean_per_query_ms"],
               *t["speed_ratio"], t["median_ratio"])
    for k, row in zip(("v01", "judge", "qwen"), answers, strict=True):
        t = data[k if k != "v01" else "judge"]["12"][k]["first_pass"]
        verify(row, t["per_query"]["correct"], t["per_query"]["fp"], t["pairs"]["both"])


def verify_reader_tables():
    verify_adapted()
    verify_relative()
    verify_elapsed()
    print("Reader tables    Checked paired observations, changes, timing and throughput")


if __name__ == "__main__":
    verify_reader_tables()
