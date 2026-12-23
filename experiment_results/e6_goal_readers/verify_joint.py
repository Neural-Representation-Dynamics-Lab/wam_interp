"""Recreate the decision between the trained completion models and check their costs."""
from __future__ import annotations

from audit import check, check_fields, check_interval, counts, read, same
from verify_controls import combine, walk


def cost(d, n, successes):
    check_fields(d, {"n": n, "success": successes})
    k = d["ordered"]
    check_fields(k, {"n": successes, "available": successes})
    same(k["ordered"] + k["ties"] + k["reversed"], successes)
    if successes:
        same(d["order_credit"], (k["ordered"] + .5 * k["ties"]) / successes)
    check(0 <= d["clean"] <= d["paired_success"] <= d["final_positive"] <= successes,
          "Inconsistent detection totals")
    check(d["paired_success"] <= k["ordered"], "Cutoff reversed an ordering")
    same(d["both_right"], d["paired_success"] + n - successes - d["timeout_alarm"])
    same(d["penalty"], n - d["both_right"] + d["early_real"] + d["early_codec"])
    check(0 <= d["penalty"] <= 3 * n, "Invalid episode penalty")
    if "real" in d:
        before, last = counts(d["before"]), counts(d["last"])
        same(before.neg, n)
        same(last.pos, successes)
        same(last.tp, d["final_positive"])
        check(last.fp <= d["timeout_alarm"] <= n - successes, "Inconsistent timeout alarm count")
        for window in ("real", "codec"):
            c = counts(d[window])
            same(d[window]["false_positive_episode"], d["early_" + window])
            check(d["early_" + window] <= c.fp, "Impossible false positive count")


def select(fit):
    check_fields(fit, {"rows": 14208, "positives": 258})
    names = {"joint", "movement", "motion_scores", "changes", "scalar", "ensemble", "picture"}
    alg = {"ridge02", "ridge2", "tree2", "tree4", "combined"}
    opts = fit["options"]
    check({f"{k}_{a}" for k in names for a in alg} == set(opts), "Missing development attempt")
    for record in opts.values():
        values = record["grid_penalties"]
        same(len(values), 500)
        k = round(record["cut"] * 500)
        check(1 <= k <= 500, "Invalid cutoff")
        same(k / 500, record["cut"])
        cost(record["metrics"], 259, 230)
        same(min(values), values[k - 1])
        same(min(values), record["metrics"]["penalty"])

    def score(key):
        r = opts[key]["metrics"]
        return r["penalty"], r["early_real"] + r["early_codec"], -r["paired_success"], key

    check(min(opts, key=score) == fit["winner"], "Joint selection changed")
    scalar = min((k for k in opts if k.startswith("scalar_")), key=score)
    check(fit["control"] == scalar, "Scalar selection changed")
    for rec in fit["original"].values():
        cost(rec, 259, 230)


def comparison(c, n, size):
    a = c["results"]["proposed"]
    for item in c["results"].values():
        cost(item, n, size)
    for name, v in c["comparisons"].items():
        b = c["results"][name]
        same(v["penalty_reduction"], b["penalty"] - a["penalty"])
        for stat, key, total in (("any", "both_right", n), ("successful", "paired_success", size)):
            if not total:
                continue
            delta = v[stat]
            same(delta["n"], total)
            same(delta["both"] + delta["wins"], a[key])
            same(delta["both"] + delta["losses"], b[key])
            same(delta["both"] + delta["neither"] + delta["wins"] + delta["losses"], total)
            same(delta["difference_pp"], 100 * (a[key] - b[key]) / total)


def verify_joint():
    q = read("joint-completion")
    fit, result = q["development"], q["study"]
    walk(q)
    select(fit)
    check(fit["selection"] == read("selection")["sha256"], "Original image readers differ")
    for model, key in (("proposed", "winner"), ("calibrated", "control")):
        same(result["cuts"][model], fit["options"][fit[key]]["cut"])
    old = read("prospective")
    base = result["primary"]
    comparison(base, 600, old["success"])
    methods = base["results"]
    for name, key in (("locked", "selected"), ("single", "v01")):
        term = old["terminal"]["real_endpoints"][key]
        same(methods[name]["paired_success"], term["last_step_on_success"]["correct_both"])
        same(methods[name]["early_real"], term["early_grid_any"])
        check(counts(methods[name]["last"]) == counts(term["terminal"]), "Terminal reading changed")
    for part in result["stratified"].values():
        x = part["results"]["locked"]
        comparison(part, x["n"], x["success"])
    for dimension in ("model", "task", "suite"):
        pieces = [v["results"] for k, v in result["stratified"].items() if k.startswith(dimension + "/")]
        for name, ref in methods.items():
            for stat in ("n", "success", "paired_success", "early_real", "early_codec", "timeout_alarm", "penalty"):
                same(sum(x[name][stat] for x in pieces), ref[stat])
            for position in ("real", "codec", "last", "before"):
                total = combine(counts(x[name][position]) for x in pieces)
                check(total == counts(ref[position]), "Joint totals differ across strata")
    a, b = methods["proposed"], methods["locked"]
    z = base["comparisons"]["locked"]["successful"]
    interval = z["stratified"]
    check_interval(interval)
    verdict = {"five_points": 20 * (a["paired_success"] - b["paired_success"]) >= a["success"],
               "positive_lower": interval["ci95"] is not None and interval["ci95"][0] > 0}
    for k in ("timeout_alarm", "early_real", "early_codec"):
        verdict[k] = a[k] <= b[k]
    check(verdict == result["criteria"] and all(verdict.values()) == result["passed"], "Gate mismatch")
    for item in q["cpu_check"].values():
        same(item["cpu_pictures"], 80)
        same(item["decisions"], 152)
        same(item["agreement"], 152)
    print(f"Joint goal       {fit['winner']}, {z['difference_pp']:+.2f} pp, passed = {result['passed']}")
