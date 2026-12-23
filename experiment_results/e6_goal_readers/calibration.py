"""Re-rank all candidate losses and recover the winner's thresholds from counts."""
from __future__ import annotations

from itertools import combinations
from math import fsum, isfinite

from audit import check, read, same


def decode(group, truth, size):
    """Read a run-length encoded count of errors at increasing thresholds."""
    total, knots = group
    check(isinstance(total, int) and total >= 0, "Negative count")
    check("0" in knots and all(str(k) in {str(i) for i in range(size)} for k in knots), "Invalid knots")
    previous = None
    sequence = []
    for i in range(size):
        current = knots.get(str(i), previous)
        check(isinstance(current, int) and 0 <= current <= total, "Invalid error count")
        if previous is not None:
            check(current >= previous if truth else current <= previous, "Nonmonotone errors")
        previous = current
        sequence.append(current)
    return sequence


def verify_calibration():
    spec, data = read("selection"), read("calibration")
    keys = sorted(spec["models"])
    order = ["+".join(s) for k in (1, 2, 3, 25) for s in combinations(keys, k)]
    objectives = data["objective_values"]
    check(len(order) == len(objectives) == 2626 and all(map(isfinite, objectives)), "Incomplete search")
    losses = dict(zip(order, objectives, strict=True))
    ranked = sorted(losses, key=lambda x: (losses[x], x.count("+"), x))
    best = ranked[0]
    check(ranked[:5] == spec["top"] and best == spec["chosen"] == data["chosen"], "Wrong top five")
    same(losses[ranked[1]] - losses[best], spec["verification"]["gap_1_2"])
    for name, r in spec["rules"].items():
        same(losses[name], r["selection"])
    for k, v in spec["min_loss_by_size"].items():
        subset = [key for key in ranked if key.count("+") + 1 == int(k)]
        same(len(subset), v["n"])
        check(subset[0] == v["winner"], "Incorrect result within family")
        same(losses[subset[0]], v["loss"])

    rule = spec["rules"][best]
    n = data["population"]
    phases = ("grid", "adjacent", "demonstrations")
    check(len(n) == len(data["errors"]) == 6, "Missing development stratum")
    pos = data["grid"]
    check(pos == [x / 8 for x in range(-24, 33)], "Threshold grid differs")
    amounts = [
        2 * (0.4 / sum(n[:2]) + 0.175 / n[0]), 0.4 / sum(n[:2]) + 0.175 / n[1],
        0.3 / sum(n[2:4]), 0.15 / sum(n[2:4]),
        0.2 / sum(n[4:]), 0.1 / sum(n[4:]),
    ]
    tables = []
    for s, counts in enumerate(data["errors"]):
        check(len(counts) == 17, "Expected 17 questions")
        same(sum(k for k, _ in counts), n[s])
        same(rule["dev"][phases[s // 2]][("negative", "positive")[s % 2]], n[s])
        tables.append([decode(row, s % 2, len(pos)) for row in counts])

    curve = []
    mass = []
    for h in range(17):
        curve.append([fsum(w * c[h][i] for w, c in zip(amounts, tables)) for i in range(len(pos))])
        mass.append(fsum(w * rows[h][0] for w, rows in zip(amounts, data["errors"])))
    common = [fsum(v[i] for v in curve) + .00045 * cut ** 2 for i, cut in enumerate(pos)]
    j = min(range(len(pos)), key=common.__getitem__)
    same(pos[j], rule["global_cut"])
    by_head = []
    for h, values in enumerate(curve):
        costs = [values[i] + .0018 * mass[h] * (cut - pos[j]) ** 2 + .00004 * cut ** 2
                 for i, cut in enumerate(pos)]
        by_head.append(min(range(len(pos)), key=costs.__getitem__) if mass[h] else j)
    check([pos[i] for i in by_head] == rule["cuts"], "Selected thresholds differ")
    risk = fsum(c[i] for c, i in zip(curve, by_head, strict=True))
    same(risk, rule["dev"]["cost"])
    same(.25 * common[j] + .75 * risk, losses[best])
    for s, table in enumerate(tables):
        field = ("fp", "fn")[s % 2]
        same(sum(c[i] for c, i in zip(table, by_head, strict=True)),
             rule["dev"][phases[s // 2]][field])
        same(sum(c[pos.index(0)] for c in table), rule["dev_uncalibrated"][phases[s // 2]][field])

    same(min(item["tenth"] for item in data["coverage"]), rule["band"])
    for s, q in enumerate(data["coverage"]):
        same(q["n"], n[s])
        check(q["below"] <= n[s] // 10 < q["below"] + q["equal"], "Check empirical cutoff")
        key = ("skip_negative", "skip_positive")[s]
        same(rule["dev_selective"]["grid"][key], q["skip_at_band"])
    print(f"Calibration      {len(pos)} thresholds across {len(curve)} shared questions  loss {losses[best]:.6f}")


if __name__ == "__main__":
    verify_calibration()
