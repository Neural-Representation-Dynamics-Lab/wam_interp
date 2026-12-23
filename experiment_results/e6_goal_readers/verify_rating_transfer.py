"""Check all transfer tables on CPU without importing any model weights."""

from hashlib import sha256

from audit import ROOT, check, check_interval, read, same
from grade_limit import bound

LABELS = {
    "jv": "JevAny",
    "end": "Endings",
    "end_strict": "Endings, strict",
    "pair": "Near misses",
    "pair_strict": "Near misses, strict",
}


def transfer_tables(q):
    x = q["executions"]
    tab = [
        "| Rule | TP /506 | FP /94 | Ending BA | Too early /506 | Exact /506 | Adjacent BA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    outside = [
        "| Rule | World hits | World FP | World BA | Generated hits | Generated FP | Generated BA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, name in LABELS.items():
        m = x["results"][key]
        v = m["counts"]
        tab.append(f'| {name} | {v["tp"]} | {v["fp"]} | {m["starts"]["balanced"]["point"]:.2%} | '
                   f'{v["early_success"]} | {v["exact"]} | {m["starts"]["adjacent"]["point"]:.2%} |')
        w = q["external"]["world"]["fitted"][key]
        g = q["generated"][key]
        outside.append(f'| {name} | {w["tp"]}/642 | {w["fp"]}/558 | {w["balanced"]:.2%} | '
                       f'{g["tp"]}/196 | {g["fp"]}/604 | {g["balanced"]:.2%} |')
    return "\n".join(tab), "\n".join(outside)


def verify_binary(values, p, n):
    check(values.keys() == LABELS.keys(), "Changed decision rule set")
    for row in values.values():
        tp, fp = row["tp"], row["fp"]
        check(tp+row["fn"] == p and fp+row["tn"] == n and 0 <= tp <= p and 0 <= fp <= n, "Labels")
        same(row["balanced"], .5*(tp/p+1-fp/n))
        same(row["fpr"], fp/n)
        check(row["meets"] == (50*fp <= n and 10*(tp*n+(n-fp)*p) >= 17*n*p), "Cutoff")


def verify_rating_transfer():
    z = read("rating-transfer")
    x = z["executions"]
    choice = read("fixed-choice")["runs"]
    limits = read("grade-limits")
    check(z["max_replay_error"] < 2e-4, "Independent implementation disagreement")
    check(z["plan"] == sha256((ROOT/"TRANSFER_PLAN.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
          "Changed plan")
    for name in ("ordinal.py", "rating_transfer.py"):
        check(z["code"][name] == sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
              "Changed grade program")
    check(x["draws"] == 10000 and x["seed"] == 19122026, "Replication settings")
    check(x["order"] == ["ia", "rr", "r1", "jv"], "Features")
    check(x["groups"].keys() == x["results"].keys() == LABELS.keys(), "Missing decisions")
    ref = {}
    for key in LABELS:
        rows = x["groups"][key]
        check(len(rows) == 60, "Physical starts")
        for p, n, tp, fp, exact, early, other in rows:
            check(p+n == 10 and 0 <= exact <= tp <= p and 0 <= fp <= n and 0 <= other <= n, "Membership")
            check(0 <= tp-exact <= early <= p-exact, "Adjacent events")
        vector = [sum(v) for v in zip(*rows, strict=True)]
        p, n, tp, fp, exact, early, other = vector
        stat = x["results"][key]
        check([p, n] == [506, 94], "Different episodes")
        names = ["success", "timeout", "tp", "fp", "exact", "early_success", "early_timeout"]
        check(stat["counts"] == dict(zip(names, vector, strict=True)), "Start totals")
        values = dict(exact=exact/p, fpr=fp/n, balanced=.5*(tp/p+1-fp/n), adjacent=.5*(tp/p+1-early/p))
        if key == "jv":
            ref = values.copy()
            a = choice["paired"]["data"]["overall"]["methods"]["choice"]
            check([tp, fp, exact, early+other] == [a["end"]["tp"], a["end"]["fp"],
                  a["success"]["correct_both"], a["early"]["fp"]], "Modal pair totals")
        else:
            values.update({k+"_diff": v-ref[k] for k, v in values.items()})
        for kind in ("starts", "tasks"):
            check(stat[kind].keys() == values.keys(), "Missing interval")
            for k, point in values.items():
                same(point, stat[kind][k]["point"])
                check_interval(stat[kind][k])

    verify_binary(z["generated"], 196, 604)
    gen = limits["generated"]["result"]["generated"]["methods"]["jv"]
    for k in ("tp", "fp"):
        same(gen[k], z["generated"]["jv"][k])
    for data in ("world", "world_unique"):
        cohort = z["external"][data]
        cells = cohort["limits"]
        base = limits["executions"][data]
        check(base["three"] == cells["three"], "Three-system ceiling changed")
        for name in ("jv", "four"):
            item = cells[name]
            hist = item["multiplicities"]
            check(item == dict(multiplicities=hist, **bound(hist)), "Updated ceiling")
        check(cells["four"]["maximum"] >= max(r["maximum"] for r in cells.values()), "Loss of information")
        p, n = base["three"]["positive"], base["three"]["negative"]
        check(p+n == (1200 if data == "world" else 1103), "World count")
        verify_binary(cohort["fitted"], p, n)
        for method, r in cohort["fixed"].items():
            check(r["pos"] == r["tp"]+r["fn"]+r["unknown_pos"] == p, "Coverage, positive")
            check(r["neg"] == r["fp"]+r["tn"]+r["unknown_neg"] == n, "Coverage, negative")
            if method == "choice":
                for k in ("tp", "tn", "fp", "fn"):
                    check(r[k] == cohort["fitted"]["jv"][k], "Modal counts")
    content = (ROOT/"MIXTURE.md").read_text(encoding="utf-8")
    for table in transfer_tables(z):
        check(content.count(table) == 1, "Different transfer numbers")
    print("Rating transfer  Reconstructed joint ceilings, fold totals and external results")


if __name__ == "__main__":
    verify_rating_transfer()
