"""Exact finite-panel limit for any deterministic rule on emitted grade tuples.

This is an impossibility check with the answers in hand. It never returns a
classifier. The grade tuples themselves are unnecessary once their counts of
positive and negative cases have been tabulated.
"""
from collections import Counter, defaultdict
from fractions import Fraction


def require(ok):
    if not ok:
        raise ValueError("Invalid decision counts")


def histogram(truth, symbols):
    """Compress rows to [positive, negative, number of tuples]."""
    counts = defaultdict(lambda: [0, 0])
    for y, key in zip(truth, symbols, strict=True):
        require(y in (0, 1))
        counts[tuple(key)][int(y)] += 1
    hist = Counter((p, n) for n, p in counts.values())
    return [[int(p), int(n), int(num)] for (p, n), num in sorted(hist.items())]


def unpack(hist):
    require(len(hist) == len({(p, n) for p, n, count in hist}))
    cells = []
    for p, n, count in hist:
        require(all(type(x) is int and 0 <= x <= 1200 for x in (p, n, count)))
        require(p+n and count and (p+n)*count <= 1200)
        cells.extend([(p, n)]*count)
    positive, negative = map(sum, zip(*cells, strict=True))
    require(positive > 0 and negative > 0 and positive+negative <= 1200)
    return positive, negative, cells


def bound(hist):
    """Exact upper bound with 80% class coverage and 2% answered-negative FPR."""
    pos, neg, cells = unpack(hist)
    # Pure cells have a weakly optimal decision: answer them correctly.
    free = sum(p for p, n in cells if n == 0)
    mixed = [(p, n) for p, n in cells if p and n]
    # State = false positives, unanswered positives, unanswered negatives.
    # For a fixed state the only number to maximize is true positives. Giving
    # the next entire cell a negative label preserves it and all three counts.
    best = {(0, 0, 0): free}
    for p, n in sorted(mixed, key=lambda x: -sum(x)):
        onward = best.copy()
        for (fp, left_p, left_n), tp in best.items():
            if 50*(fp+n) <= neg-left_n:
                key = (fp+n, left_p, left_n)
                if tp+p > onward.get(key, -1):
                    onward[key] = tp+p
            if (5*(left_p+p) <= pos and 5*(left_n+n) <= neg
                    and 50*fp <= neg-left_n-n):
                key = (fp, left_p+p, left_n+n)
                if tp > onward.get(key, -1):
                    onward[key] = tp
        best = onward

    # Compare rational balanced accuracies by cross multiplication. Use the
    # most answers, then fewer false positives, to break an exact tie.
    u, v, rest = -1, 1, ()
    for (fp, a, b), tp in best.items():
        x, y = pos-a, neg-b
        num = tp*y + (y-fp)*x
        den = 2*x*y
        ties = (x+y, -fp, tp, -a, -b)
        if num*v > den*u or (num*v == den*u and ties > rest):
            u, v, rest = num, den, ties
    _, minus_fp, tp, minus_a, minus_b = rest
    return dict(positive=pos, negative=neg, symbols=len(cells), mixed=len(mixed),
                ambiguous=sum(p+n for p, n in mixed), tp=tp, fp=-minus_fp,
                skipped_positive=-minus_a, skipped_negative=-minus_b,
                ratio=str(Fraction(u, v)), maximum=u/v, meets=20*u >= 17*v)


def report(truth, ratings):
    """ratings maps reader names to vectors of emitted grades or zero."""
    require(sorted(ratings) in (["ia", "r1", "rr"], ["ia", "jv", "r1", "rr"]))
    choices = {key: [key] for key in ratings}
    choices["three"] = ["ia", "r1", "rr"]
    if "jv" in ratings:
        choices["four"] = choices["three"]+["jv"]
    results = {}
    for name, fields in choices.items():
        require(all(v in range(6) for k in fields for v in ratings[k]))
        hist = histogram(truth, zip(*(ratings[k] for k in fields), strict=True))
        results[name] = dict(multiplicities=hist, **bound(hist))
    return results
