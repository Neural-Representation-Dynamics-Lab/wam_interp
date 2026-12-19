"""Validate episode-level outcomes, cutoffs, rankings and missing answers."""
from __future__ import annotations

import hashlib

from audit import ROOT, check, check_interval, check_matrix, counts, read, same
from verify_controls import combine, walk
from verify_external import validate_methods


def check_run(meta, n, plan, net="r1"):
    same(meta["n"], n)
    same(sum(meta["histogram"]), n)
    same(meta["valid"], n-meta["histogram"][0])
    check(0 <= meta["strict"] <= meta["valid"] and 0 <= meta["available"] <= meta["valid"], "Parse counts")
    pins = {"r1": "f6183d3fb865899539bc6454846c77bdc1eb17b4", "rr": "3a185b4fce2b1253643105be1f234ae618b9732f"}
    check(meta["revision"] == pins[net], "Wrong reward model revision")
    check(plan == meta["programs"]["R1.md"], "Different protocol")
    code = (ROOT/"r1_video.py").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(code).hexdigest() == meta["programs"]["r1_video.py"], "Inconsistent clip scorer")


def compare(info, n, first, other):
    same(info["n"], n)
    same(sum(info[k] for k in ("wins", "losses", "both", "neither")), n)
    same(info["wins"] + info["both"], first)
    same(info["losses"] + info["both"], other)
    same(info["difference_pp"], 100*(first-other)/n)
    if "stratified" in info:
        check_interval(info["stratified"])


def order(r, n):
    same(r["n"], n)
    same(sum(r[k] for k in ("wins", "ties", "losses", "missing")), n)
    low = (r["wins"] + r["ties"]/2)/n
    high = low + r["missing"]/n
    same(r["credit"], (low+high)/2)
    same(r["bounds"][0], low)
    same(r["bounds"][1], high)


def collapse(x, cutoff):
    result = [[0, 0, 0] for _ in range(3)]

    def label(i):
        return 0 if i == 0 else 1 + int(i >= cutoff)

    check(len(x) == 6 and all(len(r) == 6 for r in x), "Expected six-bin rating table")
    for i in range(6):
        for j in range(6):
            result[label(i)][label(j)] += x[i][j]
    return result


def paired(q):
    n, pos = q["n"], q["outcomes"]
    check(0 < pos <= n, "Impossible terminal counts")
    for method, r in q["methods"].items():
        check_matrix(r["success"], pos)
        check_matrix(r["failure"], n-pos)
        success, failure = r["success"]["matrix"], r["failure"]["matrix"]
        first, last = counts(r["early"]), counts(r["end"])
        same(first.n, n)
        same(first.pos, 0)
        same(last.n, n)
        same(last.pos, pos)
        same(first.fp, sum(success[2])+sum(failure[2]))
        same(last.tp, sum(row[2] for row in success))
        same(last.tn, sum(row[1] for row in failure))
        same(r["timeouts_with_yes"], sum(failure[2])+failure[0][2]+failure[1][2])
        if method in {"r1", "rr", "loose", "small"}:
            s = q["scores"]["short" if method == "small" else "long"]
            matrix = s["matrix"]
            check(success == collapse(matrix, 4 if method == "loose" else 5), "Threshold mismatch")
            for rec in s["ranks"].values():
                order(rec, pos)
            hard = s["ranks"]["emitted"]
            same(hard["missing"], sum(matrix[0])+sum(row[0] for row in matrix[1:]))
            same(hard["ties"], sum(matrix[i][i] for i in range(1, 6)))
            same(hard["wins"], sum(sum(matrix[i][i+1:]) for i in range(1, 6)))


def verify_frames(q, reference):
    """Check the paired input audit, including cases with a repeated ending."""
    data = read("terminal-frames")
    n = q["n"]
    same(reference["queries"], 2*n)
    same(sum(reference["prefix_counts"].values()), n)
    same(sum(reference["widths"].values()), n)
    check(data["inputs"] == reference, "Audit used different clips")
    for mode, batch, groups, patches in (("paired", 10, 17, 1024), ("small", 16, 4, 256)):
        result = data[mode]
        same(result["same_prefix"], n)
        same(result["batch"], batch)
        same(result["groups"], groups)
        same(result["tokens_per_group"], patches)
        cells = result["table"]
        check(len(cells) == 2, "Unknown terminal state")
        for label, size in enumerate([n-q["outcomes"], q["outcomes"]]):
            rows = cells[label]
            check(len(rows) == 2 and all(len(row) == 2 for row in rows), "Expected 2 by 2 frame counts")
            check(all(type(v) is int and v >= 0 for row in rows for v in row), "Invalid audit count")
            same(sum(map(sum, rows)), size)
            same(rows[0][1], 0)
        same(sum(sum(rows[0]) for rows in cells), reference["same_end"])
        check([list(map(sum, row)) for row in cells] ==
              [list(map(sum, row)) for row in data["paired"]["table"]], "Raw frames differ across resolutions")
    paired_audit = read("same-patches")
    config = paired_audit["profiles"]
    check(config["r1"]["manifest"] == data["manifest"], "Different R1 assets")
    check(config["r1"]["video"] != config["rr"]["video"], "Expected two processor templates")
    same(config["rr"]["default_limit"], 8)
    same(config["r1"]["default_limit"], 768)
    for key in ("paired", "small"):
        check(paired_audit[key] == dict(data[key], equal_calls=2*n), "Different paired preprocessor inputs")
    for script in ("r1_video.py", "r1_infer.py"):
        check(paired_audit["programs"][script] == data["programs"][script], "Preprocessing code changed")
    print(f"Frame audit      {n} pairs at two resolutions")


def verify_private(data, net):
    a = data["paired"]
    original = read("prospective")
    q = a["total"]
    n, pos = q["n"], q["outcomes"]
    same(n, original["cases"])
    same(pos, original["success"])
    same(a["inputs"]["queries"], 2*n)
    for profile in a["profiles"].values():
        check_run(profile, 2*n, data["plan"], net)
    paired(q)
    for sub in a["strata"].values():
        paired(sub)
    for dim in ("suite", "model"):
        parts = [v for k, v in a["strata"].items() if k.startswith(dim + "/")]
        same(sum(x["n"] for x in parts), n)
        same(sum(x["outcomes"] for x in parts), pos)
        for key, r in q["methods"].items():
            for step in ("early", "end"):
                check(counts(r[step]) == combine(counts(h["methods"][key][step]) for h in parts), "Stratum mismatch")
            for outcome in ("success", "failure"):
                for i, row in enumerate(r[outcome]["matrix"]):
                    for j, item in enumerate(row):
                        same(item, sum(h["methods"][key][outcome]["matrix"][i][j] for h in parts))
    primary = q["methods"][net]
    for key, effect in a["gains"].items():
        other = q["methods"][key]
        compare(effect["both"], pos, primary["success"]["correct_both"], other["success"]["correct_both"])
        compare(effect["first"], n, primary["early"]["correct"], other["early"]["correct"])
        compare(effect["last"], n, primary["end"]["correct"], other["end"]["correct"])
    locked = original["terminal"]["real_endpoints"]["selected"]
    check(q["methods"]["locked"]["success"] == locked["last_step_on_success"], "Comparator changed")
    print(f"{net} exact pair    {primary['success']['correct_both']}/{pos} successful episodes")


def verify_generated(data, net):
    q = data["generated"]
    check_run(q["profile"], 800, data["plan"], net)
    totals = (267, 337, 196)
    check([sum(row) for row in q["grades"]] == list(totals), "Completion labels differ")
    check(list(map(sum, zip(*q["grades"], strict=True))) == q["profile"]["histogram"], "Grades differ")
    for name, row in q["methods"].items():
        c = counts(row["full"])
        cells = row["confusion"]
        for total, entries in zip(totals, cells, strict=True):
            same(total, sum(entries))
        check(cells[2] == [c.unknown_pos, c.fn, c.tp], "Positive results differ")
        check(list(map(sum, zip(*cells[:2], strict=True))) == [c.unknown_neg, c.tn, c.fp], "Negative results differ")
        if name in (net, "loose"):
            limit = 4 if name == "loose" else 5
            for row, g in zip(cells, q["grades"], strict=True):
                check(row == [g[0], sum(g[1:limit]), sum(g[limit:])], "Grade threshold error")
    first = counts(q["methods"][net]["full"])
    for name, effect in q["comparisons"].items():
        other = counts(q["methods"][name]["full"])
        compare(effect["pooled"], 800, first.tp+first.tn, other.tp+other.tn)
        same(effect["groups"], 558)
        same(effect["change"], ((first.tp - other.tp)/196 + (first.tn - other.tn)/604)/2)
        check_interval(effect["ci"])
    for value in q["order"].values():
        order(value, 196*604)


def verify_episodic(net="r1"):
    data = read("episodic" if net == "r1" else "episodic-sft")
    walk(data)
    verify_private(data, net)
    verify_generated(data, net)
    ext = data["external"]
    check_run(ext["profile"], 1103, data["plan"], net)
    if net == "r1":
        verify_frames(data["paired"]["total"], data["paired"]["inputs"])
    other = read("external-outcomes")
    validate_methods(ext["scores"], other["positive"], 1200)
    for arm in ext["order"].values():
        n = arm["eligible"]
        same(n, sum(k["sides"] for k in arm["grouped"]))
        for label in ("wins", "ties", "losses", "missing"):
            same(arm[label], sum(row[label] for row in arm["grouped"]))
        for k in arm["grouped"]:
            same(k["size"]*k["sides"], k["wins"] + k["losses"] + k["ties"] + k["missing"])
        low = sum((k["wins"] + .5*k["ties"])/k["size"] for k in arm["grouped"])/n
        high = low + sum(k["missing"]/k["size"] for k in arm["grouped"])/n
        same(low, arm["bounds"][0])
        same(high, arm["bounds"][1])
        same((low+high)/2, arm["mean"])
    print(f"{net} checks        Validated generated clips and external simulator outcomes")


if __name__ == "__main__":
    verify_episodic()
