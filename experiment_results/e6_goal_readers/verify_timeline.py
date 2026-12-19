"""Recover error and censoring statistics on the matched simulator timeline."""
from __future__ import annotations

from audit import check, counts, ratio, read, same


def block(values, y, answer):
    """Four states of follow-up for each class pair, summing over preceding events."""
    offset = 8 * (2 * y + answer)
    return [values[offset + j] + values[offset + 4 + j] for j in range(4)]


def bounds(data, v):
    s = sum(v)
    event = v[1] + v[2]
    same(data["n"], s)
    same(data["observed_event"], event)
    same(data["unresolved"], v[3])
    for x, expected in zip(data["limits"], (event, event + v[3]), strict=True):
        same(x, ratio(expected, s))


def difference(x, a, b):
    """Inputs are [event count, fully observed eligible count]."""
    check(a == x["high"][:2] and b == x["low"][:2], "Unexpected event contrast")
    same(x["difference"], a[0] / a[1] - b[0] / b[1] if a[1] and b[1] else None)
    same(x["replicates"], 10000)
    for k in ("high", "low"):
        total = x[k][1]
        check(0 <= x[k][2] <= min(60, total), "Distinct starts")
    check(0 <= x["supported"] <= x["replicates"], "Bootstrap support")
    if x["supported"] < 9500:
        check(x["interval"] is None, "Insufficient paired resamples")
    else:
        lo, hi = x["interval"]
        check(-1 <= lo <= hi <= 1, "Invalid percentile range")


def verify_timeline():
    data = read("timing-errors")
    same(data["starts"], 60)
    check(data["reader"] == read("selection")["chosen"], "Unexpected timing reader")
    study = read("prospective")
    for name, p in data["panels"].items():
        c = counts(p["errors"])
        same(c.n, data["rows"])
        if name != "start_y":
            view, reader = name.split("_")
            check(c == counts(study["overall"][reader][view]["all"]), "Timeline and control differ")
        last = 0
        for n in (1, 2, 4, 8):
            values = p["cubes"][str(n)]
            check(len(values) == 32 and all(isinstance(k, int) and k >= 0 for k in values), "Count cube")
            check([sum(values[i:i+8]) for i in range(0, 32, 8)] == [c.tn, c.fp, c.fn, c.tp], "Mismatched counts")
            censored = sum(v for i, v in enumerate(values) if i % 4 >= 2)
            check(last <= censored, "Follow-up censoring cannot decrease")
            last = censored
        v = p["cubes"]["4"]
        tn, fp = block(v, 0, 0), block(v, 0, 1)
        bounds(p["fp_bounds"], fp)
        bounds(p["tn_bounds"], tn)
        difference(p["imminent"], [fp[1], sum(fp[:2])], [tn[1], sum(tn[:2])])
        difference(p["alarm"], [fp[1], fp[1] + tn[1]], [fp[0], fp[0] + tn[0]])
        difference(p["recent"], [sum(v[20:24]), c.fn], [sum(v[28:32]), c.tp])
    print(f"Timeline         {data['rows']:,} queries per reader  four tolerances  censoring counted")
