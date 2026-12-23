"""Independent small-instance checks and numerical audit of rating collisions."""
import itertools
from hashlib import sha256

from audit import ROOT, check, check_interval, read, same
from lookup_limit import result


def exhaustive():
    for permutation in itertools.permutations(range(4)):
        for seed in range(12):
            mat = [[(i*7+j*j+seed*j+seed**2*i) % 5 for j in permutation] for i in permutation]
            brute = max(sum(w for i, row in enumerate(mat) for j, w in enumerate(row)
                            if a[i] == 0 and a[j] == 1)
                        for a in itertools.product((0, 1), repeat=4))
            check(result(mat)["best"] == brute, "Lookup bound differs from explicit search")
    check(result([[70]])["best"] == 0, "Same observation cannot give two decisions")
    check(result([[4, 7], [11, 3]])["best"] == 11, "Reverse edges")


def lookup_table(z):
    out = [
        "| Available grades | Distinct symbols | Identical pairs | Different pairs | Best exact count |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    methods = {"ia": "RoboJudge", "rr": "RoboReward", "r1": "Reward-R1", "jv": "JevAny",
               "three": "First three", "four": "All four"}
    for k, label in methods.items():
        item = z["cells"][k]
        out.append(f'| {label} | {item["symbols"]} | {item["identical"]} | {item["different"]} | '
                   f'{item["best"]}/506 |')
    return "\n".join(out)


def verify_collisions():
    exhaustive()
    z = read("rating-collisions")
    code = (ROOT/"lookup_limit.py").read_bytes().replace(b"\r\n", b"\n")
    check(z["programs"]["lookup_limit.py"] == sha256(code).hexdigest(), "Lookup solver changed")
    cells = z["cells"]
    for key, v in cells.items():
        m = v["matrix"]
        q = result(m)
        check(v == dict(**q, matrix=m, independent=q["best"]), "Both solver checks")
        check(q["pairs"] == 506, "Pair count")
    check(cells["four"]["best"] >= max(v["best"] for v in cells.values()), "More information")
    freq = z["changed"]
    check(len(freq) == 5 and sum(freq) == 506 and min(freq) >= 0, "Number changed")
    check(freq[0] == cells["four"]["identical"], "Unchanged count")
    check(sum(j*v for j, v in enumerate(freq)) == sum(cells[k]["different"] for k in ("ia","rr","r1","jv")),
          "Changed grade total")
    groups = z["groups"]
    check(len(groups) == 60, "Starts")
    for n, changed, correct, both in groups:
        check(0 <= both <= min(changed, correct) and changed+correct-both <= n <= 10, "Joint totals")
    n, d, c, b = map(sum, zip(*groups, strict=True))
    locked = read("episodic")["paired"]["total"]["methods"]["locked"]["success"]
    check(n == 506 and d == cells["four"]["different"] and c == locked["correct_both"], "Pair audit")
    check(c-b == 118 and b == 99, "Reader successes by distinguishability")
    for panel in z["intervals"].values():
        for k, point in [("differences", d/n), ("locked", c/n), ("advantage", (c-d)/n)]:
            same(panel[k]["point"], point)
            check_interval(panel[k])

    details = z["sensitivity"]["dependence"]
    counts = {}
    for key, length in [("task", 10), ("policy", 5), ("appearance", 2)]:
        blocks = details[key]["blocks"]
        check(len(blocks) == length, "Block count")
        for block, sub in blocks.items():
            rest = details[key]["omit"][block]
            for v in (sub, rest):
                check(0 <= v["best"] <= v["different"] <= v["pairs"], "Impossible lookup")
                check(v["different"]+v["identical"] == v["pairs"], "Timing totals")
            check(sub["best"]+rest["best"] >= cells["four"]["best"], "Coarser partition")
            for metric, total in (("pairs", n), ("locked", c), ("different", d)):
                check(sub[metric]+rest[metric] == total, "Omission totals")
        check(sum(v["pairs"] for v in blocks.values()) == n, "Disjoint subsets")
        counts[key] = sum(v["best"] for v in blocks.values())
        check(cells["four"]["best"] <= counts[key] <= d, "Partition upper bound")
    joint, finest = (details[k]["best"] for k in ("task_policy", "task_policy_appearance"))
    check(max(counts["task"], counts["policy"]) <= joint <= finest <= d, "Joint partitions")
    check(counts["appearance"] <= finest, "Appearance partition")
    for v in z["sensitivity"]["resampled"].values():
        for stat in v.values():
            check(0 <= stat["positive"]+stat["ties"] <= 10000, "Resample counts")
            lo, mid, hi = stat["quantile"]
            check(-1 <= lo <= mid <= hi <= 1, "Descriptive quantiles")
    page = (ROOT/"COLLISIONS.md").read_text(encoding="utf-8")
    check(page.count(lookup_table(z)) == 1, "Rating collision table drift")
    print("Timing bound     Solved the paired grade tables and checked start and task totals")


if __name__ == "__main__":
    verify_collisions()
