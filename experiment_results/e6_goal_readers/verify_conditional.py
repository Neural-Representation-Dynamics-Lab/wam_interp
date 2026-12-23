"""Reconstruct pooled AP, Brier scores and within-clock pair comparisons."""
from fractions import Fraction
from math import ceil, floor

from audit import ROOT, check, check_interval, read, same
from verify_controls import POLICIES
from verify_prediction import FULL, BASE


def block_limits(total, pos, m, k):
    """Extrema of this block's contribution to the AP numerator, including ties."""
    check(all(type(x) is int for x in (total, pos, m, k)), "Expected count data")
    check(0 <= pos <= total and m > 0 and 0 <= k <= m, "Invalid prefix or block")
    # For the j-th positive, the smallest precision has every negative already
    # included and just j more positives. The largest puts all k in one top tie.
    low = sum((Fraction(pos + j, total + m - k + j) for j in range(1, k + 1)), Fraction(0))
    high = Fraction(k * (pos + k), total + k) if k else Fraction(0)
    return low, high


def ap_limits(blocks):
    """Read only the two counts per rank block. Ties must not cross a boundary."""
    total = pos = 0
    low = high = Fraction(0)
    for block in blocks:
        m, k = block["n"], block["positives"]
        left, right = block_limits(total, pos, m, k)
        low += left
        high += right
        total += m
        pos += k
    check(pos > 0, "AP undefined without a positive")
    return low / pos, high / pos


def order_bounds(rows):
    """Outward-rounded AP bounds implied by coarse counts, separately per population."""
    populations = (
        ("transfer", "Two held-out policies"), ("openwam", "OpenWAM"),
        ("lingbot_va", "LingBot-VA"), ("fastwam_idm", "FastWAM Optional IDM"),
        ("fasterwam", "Faster-WAM"), ("longwam_idm", "Long-WAM IDM"),
        ("all", "All five"), ("suite/idb", "All five, ordinary"),
        ("suite/ood", "All five, variants"),
    )
    table = [
        "| Population | All, minimum AP | Motion, maximum AP | Minimum AP gain |",
        "|---|---:|---:|---:|",
    ]
    for name, title in populations:
        rank = rows[name]["rank"]
        lo = ap_limits(rank[FULL])[0]
        hi = ap_limits(rank[BASE])[1]
        left = floor(10000 * lo) / 10000
        right = ceil(10000 * hi) / 10000
        delta = floor(10000 * (lo - hi)) / 10000
        table.append(f"| {title} | {left:.4f} | {right:.4f} | {delta:+.4f} |")
    return "\n".join(table)


def rank_blocks(blocks, n, positives, levels):
    """Blocks include complete ties. Check possible AP even without the row scores."""
    total = pos = area = residual = 0
    for b in blocks:
        m, k = b["n"], b["positives"]
        check(0 < b["ties"] <= m and 0 <= k <= m, "Invalid rank block")
        next_level = next(f for f in levels if ceil(n*f/1000) > total)
        same(next_level, b["target"])
        check(total + m >= ceil(n*next_level/1000), "Rank block stops before cutoff")
        low, high = block_limits(total, pos, m, k)
        check(low - 1e-8 <= b["area"] <= high + 1e-8, "Infeasible AP contribution")
        s, p = b["sum_sq"], b["sum_on_positive"]
        check(0 <= s <= m and 0 <= p <= k and p*p <= k*s+1e-8, "Impossible probability sums")
        err = s - 2*p + k
        check(-1e-8 <= err <= m+1e-8, "Infeasible Brier contribution")
        area += b["area"]
        residual += err
        total += m
        pos += k
    same(total, n)
    same(pos, positives)
    return area/positives, residual/n


def validate_table(q, ref, levels):
    n = q["pairs"]
    h, p, e = q["informative"], q["positive_matched"], q["eligible_matched"]
    check(0 < h <= q["groups"] <= q["n"] <= 6*q["groups"], "Invalid group count")
    check(h <= p <= min(q["positive"], n, e-h) and e <= min(q["n"], 6*h), "Invalid match count")
    check(e-h <= n <= min(9*h, 5*p, 5*(e-p)), "Impossible cross-start pair count")
    check(2*q["tasks"] <= q["starts"] <= 6*q["tasks"] <= 60, "Invalid start coverage")
    if ref:
        for label in ("n", "positive"):
            same(ref[label], q[label])
        check(q["methods"].keys() == ref["methods"].keys(), "Predictors differ")
    metrics = {}
    for key in (FULL, BASE):
        ap, brier = rank_blocks(q["rank"][key], q["n"], q["positive"], levels)
        if ref:
            same(ap, ref["methods"][key]["ap"])
            same(brier, ref["methods"][key]["brier"])
        metrics[key] = brier
    gold = q["methods"][FULL]
    for key, v in q["methods"].items():
        t = v["table"]
        check(len(t) == 3 and all(len(row) == 3 for row in t), "Expected three credit levels")
        check(all(type(x) is int and x >= 0 for row in t for x in row), "Invalid contingency")
        same(sum(map(sum, t)), n)
        for i, row in enumerate(t):
            same(sum(row), gold["table"][i][i])
        same(sum((.5*j)*sum(col) for j, col in enumerate(zip(*t))), v["credit"])
        if key == "no_change":
            same(sum(row[1] for row in t), n)
        same(v["summary"]["mean"], v["credit"]/n)
        for s in ("mean", "group_mean"):
            same(v["change"][s], gold["summary"][s]-v["summary"][s])
        for metric, floor in (("summary", 0), ("change", -1)):
            rec = v[metric]
            check_interval(rec["paired_start"])
            for bounds in (rec["paired_start"]["ci95"], rec["omit_task"]):
                if bounds:
                    check(floor <= bounds[0] <= bounds[1] <= 1, "Out-of-range estimate")
    return metrics


def aggregate(rows, metrics, name, parts):
    total = rows[name]
    for k in ("pairs", "groups", "n", "positive", "positive_matched", "eligible_matched", "informative"):
        same(total[k], sum(rows[p][k] for p in parts))
    for key in (FULL, BASE):
        same(metrics[name][key], sum(rows[p]["n"]*metrics[p][key] for p in parts)/total["n"])
    for key, v in total["methods"].items():
        for i, row in enumerate(v["table"]):
            for j, count in enumerate(row):
                same(count, sum(rows[p]["methods"][key]["table"][i][j] for p in parts))
        same(v["summary"]["group_mean"], sum(
            rows[p]["informative"]*rows[p]["methods"][key]["summary"]["group_mean"]
            for p in parts
        )/total["informative"])


def verify_conditional():
    data = read("clock-matched")
    reference = read("prediction-new")["groups"]
    check(data["keys"] == ["model", "suite", "task", "unit", "t", "y0", "other"], "Clock key changed")
    check(data["levels"] == [5, 10, 20, 50, 100, 200, 500, 1000], "Rank levels changed")
    for arm in ("complete", "all"):
        rows = {k: v[arm] for k, v in data["result"].items()}
        if arm == "all":
            note = (ROOT / "PREDICTION.md").read_text(encoding="utf-8")
            check(note.count(order_bounds(rows)) == 1, "AP table differs from rank counts")
        metrics = {k: validate_table(row, reference.get(k, {}).get(arm), data["levels"])
                   for k, row in rows.items()}
        aggregate(rows, metrics, "transfer", ("openwam", "lingbot_va"))
        aggregate(rows, metrics, "all", POLICIES)
        aggregate(rows, metrics, "all", ("suite/idb", "suite/ood"))
        r = rows["all"]
        gain = r["methods"][BASE]["change"]["mean"]
        print(f"Clock {arm:<10} {r['pairs']} matched pairs, +{100*gain:.2f} pp vs movement only")


if __name__ == "__main__":
    verify_conditional()
