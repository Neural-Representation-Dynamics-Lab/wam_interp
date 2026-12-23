"""Rebuild the descriptive interval split from the five private motion exports.

Run without arguments for an offline check of the published aggregate.
Pass a directory of motion2-*.json.gz exports to emit aggregate JSON on stdout.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from audit import check, read, same
from verify_controls import POLICIES

ERRORS = ("lookup", "forecast", "local_forecast")
SPLITS = ("all", "retained", "excluded")


def summarize(rows):
    episodes = defaultdict(list)
    for r in rows:
        episodes[r["task"], r["case"]].append(r)
    tasks = defaultdict(list)
    for (task, _), windows in episodes.items():
        tasks[str(task)].append({k: fmean(w[k] for w in windows) for k in ERRORS})
    means = {t: {"episodes": len(group), **{k: fmean(e[k] for e in group) for k in ERRORS}}
             for t, group in tasks.items()}
    return {"windows": len(rows), "episodes": len(episodes), "tasks": means,
            **{k: fmean(m[k] for m in means.values()) for k in ERRORS}}


def build(directory):
    rows = []
    seen = set()
    for policy in POLICIES:
        with gzip.open(directory / f"motion2-{policy}.json.gz", "rt", encoding="utf-8") as stream:
            batch = json.load(stream)
        for r in batch:
            uid = (r["case"], r["t"])
            check(r["model"] == policy and uid not in seen, "Wrong policy or duplicate window")
            seen.add(uid)
            check(all(math.isfinite(r[k]) and r[k] >= 0 for k in (*ERRORS, "quality")),
                  "Invalid distance")
            same(r["quality"], max(r["tracker4"], r["tracker8"]))
            check(r["kept"] == (r["quality"] <= 2), "Inconsistent tracking decision")
        rows.extend(batch)
    return {"all": summarize(rows), "retained": summarize([r for r in rows if r["kept"]]),
            "excluded": summarize([r for r in rows if not r["kept"]])}


def verify_split(data):
    panel = read("motion-replication")["panels"]["all/all"]
    check(set(data) == set(SPLITS), "Unknown interval subset")
    for name, expected in zip(SPLITS, (panel["total"], panel["kept"], panel["total"] - panel["kept"]),
                              strict=True):
        sub = data[name]
        same(sub["windows"], expected)
        tasks = sub["tasks"]
        check(tasks.keys() == panel["all"]["task_means"].keys(), "Missing task")
        same(sum(t["episodes"] for t in tasks.values()), sub["episodes"])
        for t, row in tasks.items():
            check(0 < row["episodes"] <= 60, "Invalid task support")
            for k in ERRORS:
                check(math.isfinite(row[k]) and row[k] >= 0, "Invalid task error")
                if name == "all":
                    same(row[k], panel["all"]["task_means"][t][k])
        for k in ERRORS:
            same(sub[k], fmean(t[k] for t in tasks.values()))
        if name != "excluded":
            ref = panel["all" if name == "all" else "selected"]
            same(sub["episodes"], ref["episodes"])
            for k in ERRORS:
                same(sub[k], ref["values"][k])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify_split(read("interval-split"))
    else:
        result = build(Path(sys.argv[1]))
        verify_split(result)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
