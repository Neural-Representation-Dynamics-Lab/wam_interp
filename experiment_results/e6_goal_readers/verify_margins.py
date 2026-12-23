"""Are two correct answers needed to order a pair? Rebuild the diagnostic tables."""
from __future__ import annotations

from audit import check, check_interval, read, same

READERS = {"judge", "qwen", "molmo", "floraq4", "equal", "v01", "locked"}


def terminal(end):
    for label, methods in end.items():
        size = 94 if label == "timeout" else 506
        check(set(methods) == READERS, "Incomplete score comparison")
        for q in methods.values():
            same(q["n"], size)
            same(q["available"], size)
            matrix = q["joint"]
            check(len(matrix) == 4 and all(len(row) == 3 for row in matrix), "Wrong ordering table")
            check(all(type(z) is int and z >= 0 for row in matrix for z in row), "Invalid entry")
            same(sum(map(sum, matrix)), size)
            same(matrix[1][0]+matrix[1][1]+matrix[2][1]+matrix[2][2], 0)
            same(len(q["by_policy"]), 5)
            for j, field in enumerate(("reversed", "ties", "ordered")):
                same(sum(z[j] for z in matrix), q[field])
                same(sum(r[field] for r in q["by_policy"].values()), q[field])
            same(q["credit"], (q["ordered"] + .5*q["ties"])/size)
            same(q["v01_delta"], q["credit"]-methods["v01"]["credit"])
            check_interval(q["ci"])
            check_interval(q["against_v01"])
    check(end["success"] == end["same_cases_all"], "Incorrect restriction to one change")
    locked = end["success"]["locked"]
    same(locked["ordered"], 487)
    same(locked["joint"][1][2], 217)
    same(end["success"]["v01"]["joint"][1][2], 193)


def grid(data):
    for view in ("real", "rt"):
        group = data[view]
        check(set(group["arms"]) == READERS, "Missing grid estimate")
        same(group["all"], 31631)
        same(group["cells"], 190)
        same(group["supported"], 118)
        same(group["comparisons"], 34538)
        for arm in group["arms"].values():
            credit = mean = n = support = 0
            for size, cells, lost, tied, won in arm["blocks"]:
                check(0 < size and 0 < cells and min(lost, tied, won) >= 0, "Invalid score comparison")
                same(lost+tied+won, cells*size)
                credit += won+.5*tied
                mean += (won+.5*tied)/size
                support += cells
                n += cells*size
            same(n, group["comparisons"])
            same(support, group["supported"])
            same(arm["auc_pooled"], credit/n)
            same(arm["auc_equal"], mean/support)
            check(0 <= arm["change_ap"] <= 1, "Impossible AP")


def verify_margins():
    data = read("question-order")
    terminal(data["end"])
    grid(data["grid"])
    print("Relative scores  Rebuilt ordering of terminal pairs and within-cell comparisons")


if __name__ == "__main__":
    verify_margins()
