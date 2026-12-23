"""Dependence checks for repeated WorldFailBench videos. No episode IDs are released."""
from __future__ import annotations

from collections import Counter, defaultdict

from audit import check, check_fields, read, same

METHODS = ("rr", "r1", "selected", "v01")
RANK = ("rr", "r1", "ia")
COLUMNS = ("settings", "negative", "positive", "eligible", "pairs",
           *[f"{name}_{stat}" for name in METHODS for stat in ("tn", "tp")],
           *[f"{name}_{stat}" for name in RANK for stat in ("concrete", "average", "tied", "distinct", "missing")])


def components(records):
    """Join the two sides of each setting and all settings reusing a video."""
    adjacent = defaultdict(set)
    tasks, groups = {}, defaultdict(set)
    for r in records:
        key = r["pair"]
        check(tasks.setdefault(key, r["task"]) == r["task"], "Setting crosses tasks")
        groups[r["video"]].add(key)
    for group in groups.values():
        for k in group:
            adjacent[k].update(group)
    done, catalog = set(), defaultdict(list)
    for root in sorted(tasks):
        if root in done:
            continue
        found, frontier = set(), {root}
        while frontier:
            k = frontier.pop()
            found.add(k)
            frontier.update(adjacent[k] - found)
        check(all(tasks[k] == tasks[root] for k in found), "Shared video across tasks")
        catalog[tasks[root]].append(sorted(found))
        done.update(found)
    return [catalog[t] for t in sorted(catalog)]


def run_boot(groups):
    """The denominators vary because linked groups need not be the same size."""
    import numpy as np

    data = np.asarray([r for task in groups for r in task], dtype=float)
    sizes = [len(task) for task in groups]
    rng = np.random.default_rng(18122026)
    draws = 10000
    by_task = np.asarray([np.asarray(rows).sum(axis=0) for rows in groups])
    w = np.column_stack([rng.multinomial(n, [1/n]*n, size=draws) for n in sizes])
    s = len(sizes)
    v = rng.multinomial(s, [1/s]*s, size=draws)
    output = {}
    for mode, block in (("connected", w@data), ("tasks", v@by_task)):
        cols = {k: values for k, values in zip(COLUMNS, block.T, strict=True)}
        with np.errstate(divide="ignore", invalid="ignore"):
            ba = {k: .5*(cols[k+"_tn"]/cols["negative"]+cols[k+"_tp"]/cols["positive"]) for k in METHODS}
            contrast = {"r1_minus_rr": ba["r1"]-ba["rr"], "selected_minus_v01": ba["selected"]-ba["v01"]}
            for key in RANK:
                contrast[key+"_gain"] = (cols[key+"_average"]-cols[key+"_concrete"])/cols["eligible"]
        output[mode] = {}
        for name, values in contrast.items():
            valid = values[np.isfinite(values)]
            check(len(valid) >= .95*draws, "Insufficient draws")
            output[mode][name] = dict(valid=len(valid), ci95=np.quantile(valid, [.025, .975]).tolist())
    return output


def verify_groups(replay=False):
    data = read("linked-settings")
    groups = data["groups"]
    check(tuple(data["columns"]) == COLUMNS, "Incorrect group fields")
    same(len(groups), 5)
    rows = [dict(zip(COLUMNS, row, strict=True)) for task in groups for row in task]
    check(Counter(z["settings"] for z in rows) == {1: 42, 2: 6, 3: 2}, "Disconnected settings")
    for g in rows:
        same(g["negative"] + g["positive"], 20*g["settings"])
        check(0 <= g["eligible"] <= 2*g["settings"], "Invalid size")
        for tag in METHODS:
            for key, den in [("tn", "negative"), ("tp", "positive")]:
                check(0 <= g[tag+"_"+key] <= g[den], "Invalid score")
        for k in RANK:
            same(g[k+"_average"]-g[k+"_concrete"], g[k+"_tied"]+g[k+"_distinct"])
            check(0 <= g[k+"_missing"] <= g["pairs"], "Unknown count")
    total = {k: sum(r[k] for r in rows) for k in COLUMNS}
    check_fields(total, dict(negative=558, positive=642, eligible=92, pairs=1718, settings=60))
    binary = read("external-outcomes")["methods"]
    native = read("video-outcomes")["eligibility"]
    sources = dict(rr=read("episodic-sft")["external"], r1=read("episodic")["external"])
    for k in METHODS:
        x = (sources[k]["scores"] if k in sources else binary)[k]["overall"]
        for v in ("tn", "tp"):
            same(total[k+"_"+v], x[v])
    for k in RANK:
        summary = data["ordering"][k]
        same(sum(map(sum, summary["matrix"])) + total[k+"_missing"], total["pairs"])
        for code in ("average", "concrete", "tied", "distinct"):
            same(summary[code], total[k+"_"+code]/total["eligible"])
        same(summary["gain"], summary["average"] - summary["concrete"])
        if k == "ia":
            same(summary["average"], native["expectation"])
            same(summary["concrete"], native["greedy"])
        elif not total[k+"_missing"]:
            for key, col in (("emitted", "concrete"), ("expected", "average")):
                same(sources[k]["order"][key]["mean"], summary[col])
    if replay:
        for mode, chunk in run_boot(groups).items():
            for name, rec in chunk.items():
                check_fields(data["resampling"][mode][name], rec)
    print("Linked settings  60 settings in 50 groups" + (", resampling verified" if replay else ""))


if __name__ == "__main__":
    verify_groups(replay=True)
