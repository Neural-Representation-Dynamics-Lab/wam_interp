"""Recompute measurement checks using counts. Requires only the standard library."""
from __future__ import annotations

from collections import Counter
from math import isfinite

from audit import (
    check, check_fields, check_interval, check_matrix, counts, paired,
    ratio, read, same,
)
from measurement import Counts, two_streams

POLICIES = ("fastwam_idm", "openwam", "lingbot_va", "fasterwam", "longwam_idm")
STREAMS = ("real", "rt", "imag")
LEVELS = ("all", "changed", "stable")


def tally(x):
    """Read the six entries that specify the entire two-by-three table."""
    check(len(x) == 6, "Wrong count vector size")
    return Counts(*x)


def components(x):
    return [getattr(x, k) for k in Counts.__annotations__]


def combine(items):
    rows = [components(row) for row in items]
    check(bool(rows), "Empty sum")
    return tally(list(map(sum, zip(*rows, strict=True))))


def contrast(a, b, details):
    """Check the paired improvement in percentage points, with abstention a miss."""
    same(a.n, b.n)
    same(details["n"], a.n)
    same(details["both"] + details["wins"], a.tn + a.tp)
    same(details["both"] + details["losses"], b.tn + b.tp)
    terms = [details[k] for k in ("both", "neither", "wins", "losses")]
    check(min(terms) >= 0, "Negative paired count")
    same(sum(terms), a.n)
    same(details["difference_pp"], 100 * (details["wins"] - details["losses"]) / a.n)
    if "error_ratio" in details:
        same(details["error_ratio"], ratio(a.n - b.tp - b.tn, a.n - a.tp - a.tn))
    for key in ("stratified", "task_bootstrap", "equal_start_stratified",
                "equal_start_task_bootstrap", "ratio_interval"):
        if details.get(key) is not None:
            check_interval(details[key])


def accounting(d):
    result = {k: counts(d[k]) for k in LEVELS}
    a, c, s = (result[k] for k in LEVELS)
    check(combine([c, s]) == a, "Stable and changed answers do not partition all questions")
    det = counts(d["change_detection"])
    expected = Counts(s.tn + s.tp, s.fp + s.fn, c.fp + c.fn, c.tn + c.tp,
                      s.unknown_neg + s.unknown_pos, c.unknown_neg + c.unknown_pos)
    check(det == expected, "Incorrect change detection accounting")
    check_fields(d, {"correct_changes": det.tp, "false_changes": det.fp,
                     "rise": c.pos, "fall": c.neg})
    return a


def walk(x):
    """Independently recompute all standard rates in nested analyses."""
    if isinstance(x, list):
        for part in x:
            walk(part)
    if not isinstance(x, dict):
        return
    if "bounds_ba" in x:
        counts(x)
        return
    if "change_detection" in x and "correct_changes" in x:
        accounting(x)
        return
    if "correct_both" in x and "matrix" in x:
        check_matrix(x)
        return
    if "ordered" in x and "available" in x and "reversed" in x:
        same(x["available"], x["ordered"] + x["reversed"] + x["ties"])
    for part in x.values():
        walk(part)


def verify_provenance():
    """Independently recreate the schedule without publishing episode records."""
    from hashlib import sha256
    from json import dumps
    import re

    q = read("provenance")
    categories = ("Camera Viewpoints", "Background Textures", "Light Conditions")
    schedule = []
    requested, realized = Counter(), Counter()
    for task in range(10):
        order = sorted(range(35, 50), key=lambda i: sha256(f"e6-15dec-v1:{task}|{i}".encode()).digest())
        for slot, index in enumerate(order[4:10]):
            schedule.append([task, slot, index, 400000 + 6000 * task + 1000 * slot])
            setting = categories[(task + slot) % 3]
            requested[setting] += 1
            realized[categories[0] if task == 7 and setting == categories[2] else setting] += 1
    check_fields(q, {"assignments": 60, "distinct_starts": 60,
                     "adjustment": {"7": 2}, "requested": dict(requested), "settings": dict(realized),
                     "collection_lock": "890ecbc86b1d11c3e8c8dbb92633a8190d62f58d7323864e5b439f24823234f5",
                     "selection_lock": read("selection")["sha256"]})
    same(len({item[3] for item in schedule}), 60)
    same(sum(q["level"].values()), 60)
    digest = sha256(dumps(schedule, separators=(",", ":")).encode()).hexdigest()
    check(q["schedule"] == digest, "Start and seed schedule mismatch")
    for field in ("capture_hashes", "release_analysis_hashes", "plan_hashes"):
        for name, h in q[field].items():
            check(re.fullmatch("[a-f0-9]{64}", h), f"Malformed digest for {name}")
    assets = q["checkpoint_inventory"]
    check(set(assets) == {*POLICIES, "wan"}, "Incomplete policy inventory")
    same(sum(x["verified"] for x in assets.values()), 38)
    for x in assets.values():
        check(x["bytes"] > 0 and re.fullmatch("[a-f0-9]{64}", x["manifest"]), "Bad model inventory")
        check(all(re.fullmatch("[a-f0-9]{40}", k) for k in x["revisions"]), "Bad checkpoint revision")
    print("Study design     60 matched starts, 60 schedules, 38 checkpoint files")


def verify_selection():
    spec = read("selection")
    models = spec["models"]
    check(set(models) == {f"v{k:02d}" for k in range(1, 26)}, "Expected 25 runs")
    totals = {"1": 25, "2": 300, "3": 2300, "25": 1}
    by_size = spec["min_loss_by_size"]
    same(spec["candidates"], sum(totals.values()))
    check({k: v["n"] for k, v in by_size.items()} == totals, "Search size mismatch")
    check(spec["top"][0] == spec["chosen"], "Selection differs from recorded lock")
    rules = spec["rules"]
    check(models.keys() <= rules.keys(), "Missing calibration")
    for tag, rule in rules.items():
        names = tag.split("+")
        check(sorted(set(names)) == names and set(names) <= models.keys(), "Invalid blend")
        check(len(rule["cuts"]) == 17 and all(map(isfinite, rule["cuts"])), "Invalid thresholds")
        check(rule["band"] >= 0, "Negative rejection width")
        check(rule["selection"] >= by_size[str(len(names))]["loss"], "Bad search minimum")
        for mode in ("dev", "dev_selective", "dev_uncalibrated"):
            for phase in ("grid", "adjacent", "demonstrations"):
                q = rule[mode][phase]
                same(q["negative"], rules["v01"]["dev"][phase]["negative"])
                same(q["positive"], rules["v01"]["dev"][phase]["positive"])
                c = Counts(q["negative"] - q["fp"] - q["skip_negative"], q["fp"], q["fn"],
                           q["positive"] - q["fn"] - q["skip_positive"],
                           q["skip_negative"], q["skip_positive"])
                if mode != "dev_selective":
                    same(c.unknown_neg + c.unknown_pos, 0)
    key = min(rules, key=lambda k: (rules[k]["selection"], len(k.split("+")), k))
    check(key == spec["chosen"], "Wrong development choice")
    same(rules[key]["selection"], min(v["loss"] for v in by_size.values()))
    print(f"Selection        {spec['candidates']:,} combinations, {key} locked")


def verify_cell_table(x):
    methods = x["table"]["methods"]
    rows = x["table"]["rows"]
    require = set()
    for model in POLICIES:
        for group in ("idb", "ood"):
            for task in range(10):
                for u in range(1 if task == 5 else 2):
                    require.add((model, group, task, u))
    check(len(rows) == 190 and {tuple(r[0]) for r in rows} == require, "Missing cell")
    check(methods == ["selected", "selective", "vote", "committee", "v01", "v02"], "Bad column order")
    for i, method in enumerate(methods):
        flags = []
        totals = [[], []]
        for r in rows:
            check(len(r) == 1 + 2 * len(methods), "Wrong width")
            sample = []
            for j in range(2):
                v = r[1 + i * 2 + j]
                check(len(v) == 8 and max(v[-2:]) <= 6, "Bad support")
                y = tally(v[:6])
                totals[j].append(y)
                sample.append((y, v[-2], v[-1]))
            result = two_streams(*sample, selective=method == "selective")
            flags.append(result)
        for v, cols in zip(("real", "rt"), totals, strict=True):
            check(combine(cols) == counts(x["overall"][method][v]["all"]),
                  f"Count mismatch across task cells for {method}/{v}")

        def summary(selection):
            a = Counter()
            for z, row in zip(flags, rows, strict=True):
                if selection(row[0]):
                    a.update(z)
                    a["cells"] += 1
            a["failed"] = a["support"] - a["pass"]
            a["unsupported"] = a["cells"] - a["support"]
            return dict(a)

        assigned = x["qualification"][method]
        check_fields(assigned["total"], summary(lambda _: True))
        for split, pos in [("by_policy", 0), ("by_appearance", 1), ("by_task", 2)]:
            if split in assigned:
                for k, sub in assigned[split].items():
                    check_fields(sub, summary(lambda label: str(label[pos]) == k))


def verify_limits(x):
    totals = x["limits"]["by_group"]
    for group, v in totals.items():
        yes, no = v["execution_success"], v["execution_failure"]
        same(yes + no, v["n"])
        same(v["unresolved"], v["n"])
        for label in ("positive", "negative"):
            check_fields(v, {"successful_execution_imagined_" + label: [0, yes],
                             "failed_execution_imagined_" + label: [0, no]})
    p = x["limits"]["paired_executions"]
    same(p["starts"], x["starts"])
    same(2 * p["policy_starts"], x["cases"])
    same(p["both"] + p["id_only"] + p["shift_only"] + p["neither"], p["policy_starts"])
    same(p["both"] + p["id_only"], totals["suite/idb"]["execution_success"])
    same(p["both"] + p["shift_only"], totals["suite/ood"]["execution_success"])
    same(2 * p["both"] + p["id_only"] + p["shift_only"], x["success"])
    same(totals["all"]["execution_success"], x["success"])
    same(totals["all"]["n"], x["cases"])


def verify_endpoints(x):
    records = x["terminal"]
    for name, q in records["real_endpoints"].items():
        a, b = counts(q["pre"]), counts(q["terminal"])
        same(q["episodes"], x["cases"])
        same(a.neg, x["cases"])
        same(a.pos, 0)
        same(b.pos, x["success"])
        same(b.n, x["cases"])
        check_matrix(q["last_step_on_success"], x["success"])
        same(q["early_grid_any"], q["early_grid_in_success"] + q["early_grid_in_timeout"])
        check(q["clean_detection"] <= q["last_step_on_success"]["correct_both"] <= b.tp,
              "Invalid last-step detections")
        check(sum(map(sum, q["known_grid"])) == x["grids"], "Missing conjunctions")
        if name in records["all_requirements_grid"]:
            real = accounting(records["all_requirements_grid"][name]["real"])
            (an, tn, fp), (ap, fn, tp) = q["known_grid"]
            check(Counts(tn, fp, fn, tp, an, ap) == real, "Wrong grid labels")


def verify_rollup(name, size):
    x = read(name)
    check(x["winner"] == read("selection")["chosen"], "Changed method")
    same(x["cases"], size)
    same(x["starts"], size // 10)
    same(x["policy_count"], len(POLICIES))
    walk(x)
    summary = {}
    for method, v in x["overall"].items():
        summary[method] = {}
        for stream in STREAMS:
            q = accounting(v[stream])
            summary[method][stream] = q
            same(q.n, x["conditions"])
            same(v[stream]["changed"]["n"], x["changes"])
            same(v[stream]["episodes"], x["cases"])
            check(tally(x["profiles"]["all"][method][stream]) == q, "Summary mismatch")
        check(len({s.pos for s in summary[method].values()}) == 1, "Different targets")
    for method in ("selected", "selective", "vote", "committee", "v01"):
        for stream in STREAMS:
            ref = summary[method][stream]
            for labels in (["suite/idb", "suite/ood"], ["model/" + m for m in POLICIES]):
                z = combine(tally(x["profiles"][k][method][stream]) for k in labels)
                check(z == ref, "Summing across strata gives different answers")
    for method, parts in x["paired"]["control"].items():
        for stream in ("real", "rt"):
            contrast(summary["selected"][stream], summary[method][stream], parts[stream])
        def both(key):
            return combine(summary[key][s] for s in ("real", "rt"))
        contrast(both("selected"), both(method), parts["both"])
    contrast(summary["selected"]["real"], summary["selected"]["rt"], x["paired"]["real_vs_rt"])
    verify_limits(x)
    verify_endpoints(x)
    if size == 600:
        verify_cell_table(x)
        verify_strata(x["paired"]["control"]["vote"]["both"])
    gate = x["qualification"]["selected"]["total"]
    same(gate["cells"], 190)
    verdict = (f"{gate['pass']}/{gate['support']} supported cells passed"
               if gate["support"] else "no cells have enough independent support")
    print(f"{name:16s} {size} episodes, {verdict}")


def verify_strata(reference):
    q = read("strata")
    check_fields(q, {"tasks": 10, "starts_per_task": 6, "episodes_per_start": 10, "seed": 20261217})
    z = q["counts"]
    check(len(z) == 60 and all(len(r) == 5 and sum(r[1:]) == r[0] > 0 for r in z), "Invalid strata")
    n, both, wins, losses, neither = map(sum, zip(*z))
    check_fields(reference, {"n": n, "both": both, "wins": wins, "losses": losses, "neither": neither,
                             "positive_starts": sum(r[2] > r[3] for r in z),
                             "negative_starts": sum(r[2] < r[3] for r in z),
                             "equal_start_pp": 100 * sum((r[2] - r[3]) / r[0] for r in z) / len(z)})
    for k, expected in enumerate(reference["omit_task_pp"]):
        subset = z[:k * 6] + z[(k + 1) * 6:]
        same(100 * sum(r[2] - r[3] for r in subset) / sum(r[0] for r in subset), expected)


def verify_stress():
    a = read("restored")
    check_fields(a, {"n_trajectories": 120, "n_views": 240, "challenged_pairs": 430, "colliding_pixels": 0})
    walk(a)
    for q in a["methods"].values():
        c = accounting(q["regular"])
        check(combine([accounting(q["ordinary"]), accounting(q["shifted"])]) == c, "Paired render mismatch")
        same(c.n, a["n_queries"])
        same(q["paired"]["n"] * 2, c.n)
        same(q["order"]["n"], 430)
        for key in ("ordinary", "covered"):
            paired(q["near"][key], 430)
    b = read("pose")
    same(b["n"], 833)
    walk(b)
    for q in b["comparisons"].values():
        same(q["changed"] + q["identical"], q["n"])
        for v in q["models"].values():
            same(v["paired"]["eligible"], q["n"])
            same(v["target"]["n"], 2 * q["n"])
            check(v["paired"]["correct_both"] <= v["order"]["ordered"] <= q["changed"],
                  "Wrong relationship between the threshold and order")
            check(0 <= v["clean_pair"] <= min(v["paired"]["correct_both"], v["other_eligible"] - v["other_flipped"]),
                  "Invalid nuisance response count")
            check(v["paired"]["correct_both"] + v["paired"]["reversed"] <= q["changed"],
                  "A reader distinguished identical paired images")
        for name, v in q["against_single"].items():
            same(v["n"], q["n"])
            a = q["models"][name]["paired"]["correct_both"]
            c = q["models"]["v01"]["paired"]["correct_both"]
            same(a, v["both"] + v["wins"])
            same(c, v["both"] + v["losses"])
            same(v["difference_pp"], 100 * (a-c) / q["n"])
            check_interval(v["stratified"])
    p = b["comparisons"]
    check_fields(p["visible_scale"], {"n": 720, "starts": 116})
    same(p["pose"]["n"] + p["joint"]["n"], p["visible_scale"]["n"])
    same(p["visible_scale"]["n"] + p["boundary"]["n"], b["n"])
    for model, v in p["visible_scale"]["models"].items():
        for group, key in (("paired", "correct_both"), ("order", "ordered"), ("target", "errors")):
            same(sum(p[arm]["models"][model][group][key] for arm in ("pose", "joint")), v[group][key])
    m = read("public-libero")
    check_fields(m, {"official_records": 424, "generated": 383, "reference": 41, "tasks": 7, "distinct_files": 420})
    for reader in m["results"].values():
        for k in ("reference", "generated"):
            v = reader[k]
            n = m[k]
            mat = v["first_last_table"]
            for target, hist in [(v["first"], map(sum, mat)), (v["last"], map(sum, zip(*mat)))]:
                u, no, yes = hist
                check_fields(target, {"n": n, "yes": yes, "no": no, "unknown": u,
                                      "yes_bounds": [yes / n, (yes + u) / n]})
                same(n, u + yes + no)
    print("Stress tests     120 restored starts, 833 simulator pairs, 424 public records")
