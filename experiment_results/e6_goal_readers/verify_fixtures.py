"""Checks for the LIBERO reset and controlled substitution experiment."""
from __future__ import annotations

from audit import check, read, same


def total(expected, blocks):
    for key, value in expected.items():
        readings = [block[key] for block in blocks]
        if isinstance(value, dict):
            total(value, readings)
        elif key in ("m", "q", "max_difference", "requested", "largest_dynamic"):
            same(value, max(readings))
        else:
            check(all(type(k) is int and k >= 0 for k in readings), "Invalid count")
            same(value, sum(readings))


def first(q, eligible):
    check(q["count"] == eligible, "First-success eligibility")
    check(0 <= q["changed"] <= eligible, "First-success mismatch")
    both = q["earlier_first"] + q["earlier_second"]
    check(both + q["only_first"] + q["only_second"] == q["changed"], "Transition counts")
    check((q["max_difference"] > 0) == (both > 0), "Missing shift")


def check_controls(q):
    rows = q["by_task"]
    check([r["task"] for r in rows] == list(range(10)), "Wrong LIBERO tasks")
    total(q["total"], rows)
    for r in rows:
        conditions = 1 if r["task"] == 5 else 2
        check(r["demos"] == 12 and r["tests"] == conditions*r["states"], "Trajectory units")
        check(r["changed_bits"] <= r["tests"], "Impossible change total")
        check(r["changed_tasks"] <= r["positions"] <= r["changed_bits"], "Invalid change counts")
        check(r["changed_task_histories"] <= min(r["changed_tasks"], r["changed_histories"]),
              "Changed too many histories")
        check(r["changed_histories"] <= min(12, r["positions"]), "History denominator")
        roots = r["poses"]
        check(roots["different"] <= roots["roots"] and (not r["changed_bits"] or roots["different"]),
              "Fixture mismatch")
        check(not r["patched_to_first"] and not r["restored_to_second"], "Residual crossover errors")
        first(r["requirements"], 12*conditions)
        first(r["whole"], 12)
        check(r["whole"]["changed"] <= r["changed_task_histories"], "Excess success shifts")
    return q["total"]


def check_replay(summary, starts, signature):
    n = summary["slots"]
    check(10*n == starts and summary["allocation"] == signature, "Inconsistent allocation")
    check(set(summary["audits"]) == {"low", "high", "ordinary", "variant"}, "Coverage")
    for r in summary["audits"].values():
        check(len(r["by_task"]) == 10, "Missing task")
        total(r["total"], r["by_task"])
        for d in r["by_task"]:
            check(d["starts"] == n and d["has_roots"] <= n, "Invalid setting count")
            check(d["poses"]["different"] <= d["poses"]["roots"], "Too many changed roots")
            check(0 <= d["requested"] <= 1e-8, "Initial state restoration")
            check(max(0, d["placement"]+d["state"]-n) <= d["match"] <= min(d["placement"], d["state"]),
                  "Invalid pairing")
            check(max(d["placement"], d["state"], d["duplicate_rgb"]) <= n, "More results than pairs")
            check((d["state"] == n) == (d["largest_dynamic"] <= 1e-8), "State tolerance")
            check((d["placement"] == n) == (d["poses"]["different"] == 0), "Placement tolerance")


def check_images(q, ref):
    tab = {str(r["task"]): r for r in ref["by_task"] if r["changed_bits"]}
    n = ref["total"]["positions"]
    check(q["audit"]["calls"] == 2*n and q["audit"]["overlap"] == 0, "Unexpected image overlap")
    for d in q["images"].values():
        check(0 <= d["same"] <= n and 0 <= d["absolute_mean"] <= 255, "Invalid pixel mean")
        check(n-d["same"] <= d["changed_pixels"] <= 128**2*(n-d["same"]), "Image differences")
    check(set(q["methods"]) == {"v01", "v23", "v24"}, "Probe models")
    for method in q["methods"].values():
        check(set(method["by_task"]) == set(tab), "Missing changes")
        total(method["total"], method["by_task"].values())
        for k, rows in method["by_task"].items():
            check(rows["n"] == tab[k]["positions"] == tab[k]["changed_bits"], "Eligibility")
            check(rows["ordered"] + rows["tie"] + rows["reversed"] == rows["n"], "Order counts")
            check(rows["first_correct"] + rows["second_correct"] == rows["n"] + rows["both"]
                  - rows["opposite"], "Pair consistency")
            check(rows["both"] <= rows["ordered"] and rows["opposite"] <= rows["reversed"],
                  "Impossible paired response")
            check(rows["task_correct"] <= rows["task_changes"] == tab[k]["changed_tasks"],
                  "Conjunction support")
            check(rows["switched"] <= rows["unchanged"] <= rows["n"], "Switch count")


def verify_fixtures():
    x = read("fixtures")
    a = read("asymmetric")
    check(x["plan"] == a["discrepancy"]["plan"] and x["images"]["reading"] == a["program"],
          "Different diagnostic records")
    for k in ("state_banks", "predicate_banks"):
        check(len(x[k]) == 10 and all(len(bytes.fromhex(v)) == 32 for v in x[k]), "Source digests")
    r = check_controls(x["cross"])
    check(r["requirements"]["changed"] == a["discrepancy"]["changes"], "Change consistency")
    check(r["changed_histories"] == a["discrepancy"]["demos"], "History consistency")
    check_images(x["images"], x["cross"])
    check_replay(x["earlier"], 60, read("provenance")["collection_lock"])
    reserved = read("reserved")
    check_replay(x["additional"], reserved["sample"]["starts"], reserved["allocation"])
    print(f"Fixture poses    {r['changed_bits']}/{r['tests']} labels differ, full recovery on substitution")


if __name__ == "__main__":
    verify_fixtures()
