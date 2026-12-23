"""Reconstruct paired throughput ratios and the readout of the second session."""
from __future__ import annotations

from hashlib import sha256
from statistics import median

from audit import ROOT, check, read, same


def repeat_tables():
    before = read("deployment")
    after = read("time-repeat")
    check(after["program"] == before["program"], "Different timing programs")
    check(after["plan"] == sha256((ROOT / "SPEED_REPEAT.md").read_bytes().replace(
        b"\r\n", b"\n")).hexdigest(), "Repeat plan changed")
    arms = {"locked", "four", "graph", "single"}
    rows = [
        "| Model | Batch | First | Second | Pass 1 | Pass 2 | Pass 3 | Single / blend | Four / graph |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    costs = [
        "| Model | Batch | Blend | Graph | Four images | One image | Setup (s) | Different calls |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, title in (("judge", "RoboJudge"), ("qwen", "Qwen")):
        record = after["readers"][key]
        s = record["check"]
        check(s["program"] == after["wrapper"] and s["plan"] == after["plan"], "Different setup")
        check(0 < s["target"] <= s["observed"] <= s["count"], "Invalid GPU sampling counts")
        check(0 <= s["active_samples"] <= s["observed"] and
              bool(s["active_samples"]) == bool(s["competitors"]), "Overlapping process counts")
        check(0 <= s["graphics"] <= s["competitors"] and s["wall_s"] > 0, "Invalid process totals")
        for b in (12, 1):
            panel = record["profiles"][str(b)]
            old = before["profiles"][f"{key}_{b}"]
            n = old["n"]
            same(panel["n"], n)
            same(panel["batch"], b)
            overhead = panel["setup_ns"]
            check(len(overhead) == 5 and min(overhead) > 0, "Invalid setup times")
            times, changed = panel["ns"], panel["changes"]
            check(set(times) == set(changed) == set(panel["inconsistent"]) == arms, "Timing arms")
            for tag in arms:
                check(len(times[tag]) == 3 and min(times[tag]) > 0, "Expected three complete passes")
                check(0 <= changed[tag] <= n*3 and 0 <= panel["inconsistent"][tag] <= n,
                      "Decision count out of range")
            check(0 <= panel["graph_changed"] <= n*3, "Invalid graph disagreement")
            ratios = {k: [a / c for a, c in zip(times[i], times[j], strict=True)]
                      for k, i, j in (("match", "four", "locked"), ("one", "single", "locked"),
                                      ("graph", "four", "graph"))}
            for x, y in zip(ratios["match"], panel["paired"], strict=True):
                same(x, y)
            same(median(ratios["match"]), panel["median"])
            values = [old["ratios"]["four__locked"]["median"], panel["median"], *panel["paired"],
                      median(ratios["one"]), median(ratios["graph"])]
            rows.append(f"| {title} | {b} | " + " | ".join(f"{v:.2f}×" for v in values) + " |")
            ms = [median(times[t]) / n / 1e6 for t in ("locked", "graph", "four", "single")]
            costs.append(f"| {title} | {b} | " + " | ".join(f"{v:.3f}" for v in ms)
                         + f" | {sum(overhead)/1e9:.2f} | {sum(changed.values())}/{12*n} |")
    return ["\n".join(lines) for lines in (rows, costs)]


def verify_repeat():
    doc = (ROOT / "SPEED.md").read_text(encoding="utf-8")
    for table in repeat_tables():
        check(doc.count(table) == 1, "Second timing table differs")
    print("Timing repeat    Matched methods, per-pass ratios and totals checked")


if __name__ == "__main__":
    verify_repeat()
