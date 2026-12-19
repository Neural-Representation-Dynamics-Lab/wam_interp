"""Whole-instruction grading and direct question checks on the new physical panel."""
from audit import check, check_fields, check_interval, check_matrix, counts, read, same
from verify_controls import accounting, combine, contrast, tally, walk


def order_checks(d, n):
    same(d["n"], n)
    same(d["wins"] + d["losses"] + d["ties"], d["matched"])
    for method in ("greedy", "expectation"):
        v = d[method]
        r = v["ordering"]
        same(r["n"], n)
        same(r["available"], r["ordered"] + r["reversed"] + r["ties"])
        check(0 <= d["matched"] <= r["available"] <= n, "Inconsistent comparison size")
        if d["matched"] and d["matched"] == r["available"]:
            same(r["ordering_credit"], (r["ordered"] + r["ties"] / 2) / d["matched"])
        check_matrix(v["both"], n)
        c = counts(v["per_query"])
        same(c.neg, n)
        same(c.pos, n)
    if d["matched"]:
        gain = d["expectation"]["ordering"]["ordering_credit"] - d["greedy"]["ordering"]["ordering_credit"]
        same(gain, d["delta"])
        total = d["matched"] * gain
        lo = d["wins"] / 2 - d["losses"]
        hi = d["wins"] - d["losses"] / 2
        check(lo - 1e-9 <= total <= hi + 1e-9, "Delta incompatible with pair counts")
        missing = n - d["matched"]
        check_fields(d, {"bounds": [(total - missing) / n, (total + missing) / n]})


def check_grades(a, n):
    matrices = read("alignment-grades")["pairs"]
    check(set(matrices) == {"successful", "timeout"}, "Missing short-video ratings")
    hist = [0] * 5
    terminal = {}
    for k, size in (("successful", n), ("timeout", 600-n)):
        grid = matrices[k]
        check(len(grid) == 5 and all(len(row) == 5 for row in grid), "Rating matrix shape")
        check(all(type(x) is int and x >= 0 for row in grid for x in row), "Rating count")
        same(sum(map(sum, grid)), size)
        terminal[k] = [sum(col) for col in zip(*grid)]
        hist = [v + sum(row) + final for v, row, final in zip(hist, grid, terminal[k], strict=True)]
    check(hist == [706, 465, 24, 5, 0], "Instruction-grade totals")
    grid = matrices["successful"]
    rating = a["successful"]["greedy"]
    same(sum(sum(row[i+1:]) for i, row in enumerate(grid)), rating["ordering"]["ordered"])
    same(sum(row[i] for i, row in enumerate(grid)), rating["ordering"]["ties"])
    same(sum(row[4] for row in grid[:4]), rating["both"]["correct_both"])
    same(terminal["timeout"][4], a["timeouts"]["greedy"]["at_last"])
    wins = sum(v * (sum(terminal["timeout"][:i]) + .5*terminal["timeout"][i])
               for i, v in enumerate(terminal["successful"]))
    same(wins/(n*(600-n)), a["timeouts"]["greedy"]["terminal_auc"])


def verify_order():
    early = read("diagnostic-order")
    for name, n in (("near", 430), ("pilot", 240)):
        record = early[name]
        same(record["exposure"]["queries"], 2 * n)
        table = record["comparisons"]
        order_checks(table["all"], n)
        same(sum(x["n"] for k, x in table.items() if k != "all"), n)
        for x in table.values():
            order_checks(x, x["n"])
    a = read("native-transfer")
    obs = read("prospective")
    n = obs["success"]
    same(a["exposure"]["queries"], 1200)
    order_checks(a["successful"], n)
    check_grades(a, n)
    for col in ("model", "suite", "task"):
        parts = [p for k, p in a["successful_by_group"].items() if k.startswith(col + "/")]
        same(sum(v["n"] for v in parts), n)
        for p in parts:
            order_checks(p, p["n"])
        for k in ("wins", "ties", "losses", "matched"):
            same(sum(v[k] for v in parts), a["successful"][k])
    for axis in ("within_task", "over_tasks"):
        check_interval(a["cluster"][axis])
    for v in a["timeouts"].values():
        same(v["n"], 600 - n)
        check_matrix(v["pred"], v["n"])
        rows = v["pred"]["matrix"]
        same(v["at_last"], sum(r[2] for r in rows))
        same(v["at_either"], sum(rows[2]) + rows[0][2] + rows[1][2])
        same(v["missing"], v["pred"]["abstained"])
    print(f"Native timing    {n}/600 successes with adjacent-frame questions")


def verify_extension():
    x = read("off-the-shelf")
    walk(x)
    obs = read("prospective")
    grid, end = x["grid"], x["terminal"]
    check(end["winner"] == grid["winner"] == read("screen")["winner"], "Different candidate")
    same(end["success"], obs["success"])
    same(end["timeout"] + end["success"], 600)
    check(grid["winner"] in grid["results"] and grid["winner"] in end["results"], "Missing winner")
    for question in end["results"].values():
        same(counts(question["pre"]).neg, 600)
        same(counts(question["last"]).pos, end["success"])
        check_matrix(question["paired_success"], end["success"])
        check_matrix(question["paired_timeout"], end["timeout"])
        same(question["paired_timeout"]["both_no"], question["both_negative_timeout"])
        same(question["paired_timeout"]["abstained"], question["either_unknown_timeout"])
        mat = question["paired_timeout"]["matrix"]
        same(sum(mat[2]) + mat[0][2] + mat[1][2], question["wrong_alarm_timeout"])
        for key in ("eligible", "correct_both", "both_no", "both_yes", "reversed", "abstained"):
            same(sum(v[key] for v in question["by_policy"].values()), question["paired_success"][key])
    for name, entry in grid["results"].items():
        series = []
        for stream in ("real", "rt"):
            a = entry[stream]
            c = accounting(a["per_question"])
            same(c.n, obs["conditions"])
            series.append(c)
            for sub in ("by_policy", "by_suite"):
                check(c == combine(accounting(piece) for piece in a[sub].values()), "Stratum mismatch")
            for ref, detail in a["against"].items():
                ref_c = tally(obs["profiles"]["all"][ref][stream])
                contrast(ref_c, c, detail["incorrect_if_unknown"])
        for ref, detail in entry["combined"].items():
            ref_c = combine(tally(obs["profiles"]["all"][ref][s]) for s in ("real", "rt"))
            contrast(ref_c, combine(series), detail["incorrect_if_unknown"])
    print(f"Direct transfer  {len(grid['results'])} readings of both streams, {len(end['results'])} at the endpoint")
