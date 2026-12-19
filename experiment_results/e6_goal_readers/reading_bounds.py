"""What can reader errors hide? Exact finite-panel sensitivity for binary changes.

This does not estimate any error budget or validate imagined success. The inputs
describe observed agreement between a binary reader and subsequent execution.
No independence, calibration or sampling model enters the calculation.
"""

from pathlib import Path
import json

BASE = Path(__file__).resolve().parent / "numbers"


def require(ok):
    if not ok:
        raise ValueError("Invalid sensitivity calculation")


def limits(rows):
    """Bounds for each target over binary assignments with at most b flips per group.

    Supply disjoint groups as (N, executed changes, observed hits, false alarms, b).
    Each interval is marginal. Different bounds may use different flip assignments.
    """
    n = events = best_hit = best_fp = worst_hit = worst_fp = 0
    fewest = most = 0
    for size, p, a, b, k in rows:
        require(all(type(i) is int for i in (size, p, a, b, k)))
        require(0 <= a <= p <= size and 0 <= b <= size - p and 0 <= k <= size)
        n += size
        events += p
        wrong = p - a + b
        fewest += max(0, wrong - k)
        most += min(size, wrong + k)
        # At fixed spend on helpful flips, converting a miss to a hit is
        # at least as good for F1 as correcting a false alarm. Reverse for harm.
        recover = min(k, p - a)
        best_hit += a + recover
        best_fp += max(0, b - (k - recover))
        remove = min(k, a)
        worst_hit += a - remove
        worst_fp += min(size - p, b + (k - remove))
    require(events > 0)
    lower = 2 * worst_hit / (events + worst_hit + worst_fp)
    upper = 2 * best_hit / (events + best_hit + best_fp)
    return dict(disagreements=[fewest, most], hits=[worst_hit, best_hit], f1=[lower, upper])


def sensitivity(views):
    def group(view, key):
        panel = views[view]
        if key is None:
            return panel["overall"]["temporal"]
        return panel["groups"][key]["temporal"]

    def observe(key=None):
        a = group("imag", key)
        require(a["errors"] == a["fp"] + a["events"] - a["tp"])
        return (a["n"], a["events"], a["tp"], a["fp"])

    def control(key, ref):
        x = observe(key)
        v = group(ref, key)
        require((v["n"], v["events"]) == x[:2])
        return (*x, v["errors"])

    n, p, a, b = observe()
    fixed = [0, 1, 2, 3, 4, 10, 25, 50, 100, a, a + 1, p - a + b, n]
    require(len(set(fixed)) == len(fixed))
    out = dict(counts=[n, p, a, b], total={str(k): limits([(n, p, a, b, k)]) for k in fixed})
    require(out["total"][str(n)] == dict(disagreements=[0, n], hits=[0, p], f1=[0, 1]))
    for view in ("real", "rt"):
        row = control(None, view)
        d = {"budget": row[-1], "one_budget": limits([row])}
        for field in ("model", "suite", "appearance"):
            keys = sorted(k for k in views[view]["groups"] if k.startswith(field + "/"))
            rows = [control(k, view) for k in keys]
            require(tuple(map(sum, zip(*rows))) == row)
            d[field] = limits(rows)
        out[view] = d
    return out


def calculate():
    return sensitivity(json.loads((BASE / "relative-reader.json").read_bytes())["summary"]["new"]["views"])


def verify_bounds():
    saved = json.loads((BASE / "reading-limits.json").read_bytes())
    require(saved == calculate())
    print("Sensitivity      Binary assignments checked under total and grouped assumptions")


if __name__ == "__main__":
    verify_bounds()
