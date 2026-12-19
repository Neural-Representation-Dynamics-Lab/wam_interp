"""Check paired final images and the later independent panel without raw clips."""
from __future__ import annotations

import re

from audit import ROOT, check, check_interval, ratio, read, same
from verify_change import FIELDS, metrics
from verify_controls import walk

BASIC = {"anchored", "persistence", "locked", "temporal", "temporal_strict",
         "differences", "endpoint"}
RULES = BASIC | {"single"}
POLICIES = {"fastwam_idm", "fasterwam", "longwam_idm", "lingbot_va", "openwam"}


def all_clusters(rows, n, width):
    same(len(rows), n)
    for row in rows:
        check(len(row) == width and all(type(j) is int and j >= 0 for j in row),
              "Bad cluster totals")
    return [sum(z) for z in zip(*rows, strict=True)]


def support(tab):
    same(tab["pass"] + tab["failed"] + tab["unsupported"], 190)
    check(tab["pass"] <= tab["older"] <= 190, "Unexpected cell support")


def confirmed(windows, slots):
    results = []
    stronger = []
    fields = ("n", "events", "gains", "losses")
    for key, data in windows["views"].items():
        overall = data["overall"]
        ref = overall["persistence"]
        check(set(overall) == RULES, "Missing comparison")
        same(ref["calls"], 0)
        same(ref["n"], windows["questions"])
        for entry in overall.values():
            metrics(entry)
            for name in fields:
                same(entry[name], ref[name])
        for label, n in (("model", 5), ("suite", 2), ("variant", 4)):
            parts = [v for k, v in data["groups"].items() if k.startswith(label + "/")]
            same(len(parts), n)
            for part in parts:
                check(set(part) == {"temporal", "anchored", "differences", "locked", "persistence"},
                      "Inconsistent subgroup")
                for record in part.values():
                    metrics(record)
            for method in parts[0]:
                for f in FIELDS:
                    same(sum(p[method][f] for p in parts), overall[method][f])

        axes = {"tasks", "starts"} if slots > 1 else {"tasks"}
        check(set(data["boot"]) == axes, "Wrong resampling scheme")
        for table in data["boot"].values():
            for entry in [table["estimate"], *table["changes"].values()]:
                for x in entry.values():
                    check_interval(x)
        if key != "imag":
            chosen = overall["temporal"]
            results.append(chosen["errors"] < ref["errors"] and chosen["f1"] > overall["anchored"]["f1"])
            diffs = data["boot"]["tasks"]["changes"]
            f1 = diffs["anchored"]["f1"]["ci95"]
            errors = diffs["persistence"]["errors_per_1000"]["ci95"]
            stronger.append(bool(f1 and errors and f1[0] > 0 and errors[1] < 0))
    check(len(results) == 2 and all(results) == windows["passed"], "Conditional test result")
    check((all(results) and all(stronger)) == windows["stronger"], "Task-level test result")
    check(set(windows["support"]) == RULES, "Missing support")
    for row in windows["support"].values():
        support(row)
    check(windows["windows"] <= windows["questions"] <= 2 * windows["windows"], "Bad window count")


def check_terminal(data, n, total, blocks):
    same(data["n"], n)
    same(data["successes"], total)
    same(data["results"]["persistence"]["success"]["both_no"], total)
    same(data["results"]["persistence"]["timeout"]["both_no"], n-total)
    for dim, groups in (("model", 5), ("suite", 2)):
        subset = [v for key, v in data["groups"].items() if key.startswith(dim+"/")]
        same(len(subset), groups)
        same(sum(v["successes"] for v in subset), total)
        for part in subset:
            same(part["n"], n//groups)
            check(set(part["results"]) == RULES, "Missing terminal arm")
            for x in part["results"].values():
                same(x["success"]["eligible"], part["successes"])
                same(x["timeout"]["eligible"], part["n"] - part["successes"])
        for name, x in data["results"].items():
            for outcome in ("success", "timeout"):
                for f in ("correct_both", "both_no", "both_yes", "reversed", "abstained"):
                    same(sum(v["results"][name][outcome][f] for v in subset), x[outcome][f])

    check(set(blocks) == set(data["results"]) == RULES, "Missing boundary comparisons")
    reference = data["results"]["temporal"]
    for name, group in blocks.items():
        yes, passed, quiet = all_clusters(group, n//10, 3)
        same(yes, total)
        for pos, good, neg in group:
            check(good <= pos <= 10 and neg <= 10 - pos, "Bad timing totals")
        target = data["results"][name]
        same(passed, target["success"]["correct_both"])
        same(quiet, target["timeout"]["both_no"])
        if name == "temporal":
            continue
        for outcome, correct in (("success", "correct_both"), ("timeout", "both_no")):
            r = data["versus"][outcome][name]
            same(r["n"], target[outcome]["eligible"])
            same(r["n"], sum(r[i] for i in ("both", "neither", "wins", "losses")))
            same(r["wins"] + r["both"], reference[outcome][correct])
            same(r["losses"] + r["both"], target[outcome][correct])
            same(r["difference_pp"], ratio(100*(r["wins"]-r["losses"]), r["n"]))
            check_interval(r["tasks"])
            if "starts" in r:
                check_interval(r["starts"])


def check_pack(name):
    old = name == "fixed-prefix"
    x = read(name)
    walk(x)
    sample, b = x["sample"], x["blocks"]
    clip = x["prerequisites"]
    check(x["plan"] == clip["FINAL18.md"], "Plan changed")
    for source, tag in (("anchor-selection", "anchor"), ("relative-choice", "relative")):
        check(clip[source + ".json"] == read(tag + "-reader")["lock"], "Reader selection changed")
    for source in ("temporal_reader.py", "change_reader.py"):
        check(clip[source] == x["code"][source], "Different method used for evaluation")
    check(b["inputs"] == sample["inputs"], "Inconsistent inputs")
    same(b["cluster_size"], 10)
    same(b["boundary_seed"], 18122026)
    same(b["windows_seed"], 20261217 if old else 18122026)
    same(b["tasks"], 10)
    slots, starts, n = sample["slots"], sample["starts"], sample["episodes"]
    same(slots, b["slots"])
    same(starts, 10 * slots)
    same(n, 10 * starts)
    check(set(sample["per_policy"]) == set(x["replay"]) == POLICIES, "Policy set changed")
    same(sum(sample["per_policy"].values()), sample["success"])
    neither, alt, base, both = sample["task_table"]
    same(neither + alt + base + both, n//2)
    same(alt + base + 2*both, sample["success"])
    term = x["terminal"]
    same(base + both, term["groups"]["suite/idb"]["successes"])
    same(alt + both, term["groups"]["suite/ood"]["successes"])
    for k, count in sample["per_policy"].items():
        same(count, term["groups"]["model/" + k]["successes"])
    same(sum(v["checks"] for v in x["replay"].values()), 1938)
    for v in x["replay"].values():
        same(v["rows"], v["queries_same_inputs"])
        same(v["checks"], 2*v["rows"])
        same(v["calls_changed"], 0)
    check_terminal(term, n, sample["success"], b["boundary"])
    if old:
        same(slots, 6)
        same(sample["rows"], 2*n)
        win = read("relative-reader")["summary"]["new"]
    else:
        check(slots in (1, 2), "Unplanned sample size")
        same(sum(x["idb_counts"].values()), starts)
        same(sum(x["ood_counts"].values()), starts)
        win = x["windows"]
        same(sample["rows"], 2*n + 3*win["windows"])
        confirmed(win, slots)
    check(set(b["windows"]) == set(win["views"]) == {"real", "rt", "imag"}, "Unexpected streams")
    for view, table in b["windows"].items():
        check(set(table) == BASIC, "Missing arms")
        for arm, rows in table.items():
            counts = all_clusters(rows, starts, 4)
            for size, pos, pred, tp in rows:
                check(tp <= min(pos, pred) and pos+pred-tp <= size, "Bad paired cluster")
            for k, value in zip(("n", "events", "calls", "tp"), counts, strict=True):
                same(value, win["views"][view]["overall"][arm][k])
    print(f"Common history   Checked {n} exact pairs, {starts} starts and three sets of change scores")
    return x


def verify_plan(a, b, r1, comparison, committee):
    """Match aggregate output commitments to the named decisions in the protocol."""
    doc = (ROOT / "DECISIONS.md").read_text(encoding="utf-8")
    matches = re.findall(r"^\| ([^|]+?) \| `([0-9a-f]{64})` \|$", doc, re.M)
    commitments = dict(matches)
    check(len(matches) == len(commitments) == len(set(commitments.values())) == 9,
          "Expected nine distinct commitments")
    size = b["sample"]["starts"]
    check(size in (10, 20), "Unknown panel size")
    records = {
        "Initial-state analysis": a["prerequisites"]["ANCHORED.md"],
        "Within-window follow-up": a["prerequisites"]["DIFFERENCE18.md"],
        "New physical starts protocol": b["plan"],
        "Combined selections and dependencies": b["lock"],
        "20-start assignment" if size == 20 else "10-start fallback assignment": b["allocation"],
        "Reasoning checkpoint protocol": r1["plan"],
        "Matched 8B protocol": comparison["plan"],
        "Committee and cutoff protocol": committee["plan"],
    }
    for label, digest in records.items():
        check(commitments.get(label) == digest, "Decision changed for " + label)


def omission_range(rows, width):
    """Error reduction per 1,000 questions when omitting one start or task."""
    check(0 < width < len(rows) and len(rows) % width == 0, "Invalid group width")
    scores = []
    for left in range(0, len(rows), width):
        keep = rows[:left] + rows[left + width:]
        n, events, calls, hits = map(sum, zip(*keep))
        errors = (events - hits) + (calls - hits)
        check(n > 0 and 0 <= errors <= n, "Invalid remainder")
        scores.append(1000 * (events - errors) / n)
    return f"[{min(scores):+.2f}, {max(scores):+.2f}]"


def influence_table(earlier, later):
    lines = [
        "| Starts | Input | Largest single share of false alarms | Omit one start | Omit one task |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for data in (earlier, later):
        b = data["blocks"]
        for key, label in (("real", "Camera"), ("rt", "Reconstruction"), ("imag", "Forecast")):
            rows = b["windows"][key]["temporal"]
            fp = [calls - hits for _, _, calls, hits in rows]
            lines.append(f"| {len(rows)} | {label} | {max(fp)}/{sum(fp)} | "
                         f"{omission_range(rows, 1)} | {omission_range(rows, b['slots'])} |")
    return "\n".join(lines)


def verify_held():
    a = check_pack("fixed-prefix")
    b = check_pack("reserved")
    check(influence_table(a, b) in (ROOT / "HELD.md").read_text(encoding="utf-8"),
          "Single-omission table differs from matched start totals")
    verify_plan(a, b, read("episodic"), read("rating-comparison"), read("thresholds"))
    for k in ("plan", "prerequisites", "lock", "readout", "analysis", "code", "replay"):
        check(a[k] == b[k], "Mismatched records for " + k)
    check(a["blocks"]["definition"] == b["blocks"]["definition"], "Pooling changed")


if __name__ == "__main__":
    verify_held()
