"""Recompute the one-sided timing effects from anonymous response counts."""
from __future__ import annotations

from audit import check, read, same

MODELS = ("v01", "v23", "v24")
LAGS = (0, 1, 2, 4, 8)
ARMS = ("conditions", "tasks")


def lines(entry, n):
    """Each success on all four views counts once and contributes four correct calls."""
    def visit(pooled, intersection, views):
        if isinstance(pooled, list):
            check(all(len(v) == len(pooled) for v in [intersection, *views]), "Unequal count arrays")
            for i, y in enumerate(pooled):
                visit(y, intersection[i], [v[i] for v in views])
            return
        check(all(type(v) is int and v in range(n + 1) for v in views), "Invalid view count")
        check(sum(views) == pooled and max(0, pooled - 3*n) <= intersection <= min(views),
              "Inconsistent joint success count")
    check(len(entry["views"]) == 4, "Missing a matched setting")
    visit(entry["each"], entry["all_four"], entry["views"])


def counts(table):
    """Read the negative and positive successes from each 4-bit response pattern."""
    check(len(table) == 16 and all(type(k) is int and k >= 0 for k in table), "Response patterns")
    result = [sum(table)]
    for negative, positive in ((4, 2), (4, 1), (8, 2), (8, 1)):
        result.append(sum(n for pattern, n in enumerate(table) if not pattern & negative and pattern & positive))
    return result


def delta(row):
    total, near, post, pre, wide = row
    check(total > 0, "Empty delay comparison")
    return [(x-y)/total for x, y in [(post, near), (pre, near), (post, pre), (wide, near)]]


def verify_arm(arm):
    panels = arm["panels"]
    sizes = [p["n"] for p in panels]
    check([p["delayed"] for p in panels] == list(LAGS), "Incorrect positive offset")
    check(sizes == sorted(sizes, reverse=True), "Increasing stable sample")
    for p in panels:
        n = p["n"]
        for key in ("both", "positive", "negative"):
            lines(p[key], n)
        for name, maximum in [("each", 4*n), ("all_four", n)]:
            pre = p["negative"][name]
            end = p["positive"][name]
            check(len(pre) == 4 and len(end) == 2, "Expected four gaps and two positive tests")
            for k, row in enumerate(p["both"][name]):
                for i, x in enumerate(row):
                    check(max(0, pre[k]+end[i]-maximum) <= x <= min(pre[k], end[i]), "Impossible pair")
                    if p["delayed"] == 0:
                        check(row[0] == row[1], "Changed the adjacent decision")
    e = arm["effects"]
    panel = panels[-1]
    if not sizes[-1]:
        check(e is None, "No stable changes")
        return sizes
    for k in ("delayed_yes", "positive_shift"):
        lines(e[k], panel["n"])
    for stat in ("each", "all_four"):
        for key, ref in [("delayed_yes", panel["positive"]), ("positive_shift", panel["both"])]:
            arr = e[key][stat]
            expected = ref[stat] if key == "delayed_yes" else ref[stat][0]
            check([arr[0], arr[-1]] == expected and len(arr) == 5, "Wrong delayed calls")
    chosen = panel["both"]["each"]
    raw = [4*sizes[-1], *chosen[0], *chosen[-1]]
    check(raw == counts(e["patterns"]), "Four-way aggregate")
    tasks = e["tasks"]
    check(len(tasks) == 10 and [sum(x) for x in zip(*tasks)] == raw, "Task sums")
    check(all(v[0] % 4 == 0 and all(0 <= y <= v[0] for y in v) for v in tasks), "Task support")
    loo = [delta([n-k for n, k in zip(raw, task)]) for task in tasks]
    contrast = e["contrasts"]
    for j, x in enumerate(delta(raw)):
        same(x, contrast["point"][j])
        same(min(v[j] for v in loo), contrast["leave_min"][j])
        same(max(v[j] for v in loo), contrast["leave_max"][j])
        valid = contrast["valid"]
        check(valid in range(10001), "Bad bootstrap size")
        if valid >= 9500:
            check(-1 <= contrast["lower"][j] <= contrast["upper"][j] <= 1, "Bad interval")
        else:
            check(contrast["lower"] is contrast["upper"] is None, "Unsupported interval")
    return sizes


def verify_lag():
    z = read("asymmetric")
    inventory = read("selection")["models"]
    check(z["reader"] == read("provenance")["selection_lock"], "Changed cutoffs")
    check(z["networks"] == {key: inventory[key]["sha"] for key in MODELS}, "Changed network")
    check(z["settings"] == ["ordinary", "c", "b", "l"], "View order")
    check(z["seed"] == 18122026 and z["resamples"] == 10000, "Resampling settings")
    check((z["inputs"]["overlap"] == 0) == (z["removed"] is None), "Missing sensitivity to reuse")
    for key in ("estimates", "consistent", "removed"):
        if z[key] is None:
            continue
        for outcome, n in zip(ARMS, (228, 120)):
            data = z[key][outcome]
            r = data["reach"]
            check(sum(r.values()) == n and min(r.values()) >= 0, "Coverage reconciliation")
            sizes = [verify_arm(data["arms"][arm]) for arm in MODELS]
            check(sizes[0] == sizes[1] == sizes[2], "Method-dependent filtering")
            if key == "estimates":
                check(sizes[0][-1] == r["ok"] and sizes[0][0] == n-r["early"]-r["never"],
                      "Eligibility before and after follow-up")
                print("Stable delay    ", outcome, sizes[0][-1], "/", sizes[0][0], "transitions")


if __name__ == "__main__":
    verify_lag()
