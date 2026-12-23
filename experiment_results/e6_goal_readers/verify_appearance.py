"""Check paired changes in motion error on the ordinary and variant scenes."""
from statistics import mean

from audit import check, check_interval, read, same
from verify_controls import POLICIES

APPEARANCES = ("idb", "ood")
CATEGORIES = ("category/Background Textures", "category/Camera Viewpoints", "category/Light Conditions")


def check_values(x):
    for a, b, d in [
        ("lookup", "local_forecast", "local_gain"),
        ("lookup", "forecast", "adv"),
        ("fitted", "local_forecast", "local_fit"),
        ("fitted", "forecast", "generic_fit"),
        ("local_forecast", "local_real", "local_cost"),
        ("forecast", "tracker", "tracker_cost"),
        ("forecast", "tracked", "tracker_gap"),
    ]:
        same(x[a]-x[b], x[d])


def all_values(values):
    x = dict(values)
    x["generic_fit"] = x["fitted"] - x["forecast"]
    x["local_over_move"] = x["local_forecast"]/x["stationary"]
    x["generic_over_move"] = x["forecast"]/x["stationary"]
    return x


def by_task(data, cols):
    result = []
    for block in data["by_task"]:
        same(len(block), 10)
        result.append([
            all_values(dict(zip(cols, (mean(t[i] for j, t in enumerate(block) if j != drop)
                                       for i in range(len(cols))), strict=True)))
            for drop in range(10)
        ])
    for name in data["delta"]:
        omit = [b[name]-a[name] for a, b in zip(*result, strict=True)]
        bounds = data["intervals"][name]
        check_interval(bounds)
        same(bounds["valid"], 10000)
        same(min(omit), bounds["omit"][0])
        same(max(omit), bounds["omit"][1])


def verify_appearance():
    d = read("appearance")
    m = read("motion-replication")["panels"]
    cohorts = d["panels"]
    for arm in ("original", "paired_time"):
        group = cohorts[arm]
        total = group["all"]
        same(total["pairs"], 300)
        same(total["starts"], 60)
        for name, rec in group.items():
            same(rec["pairs"], rec["starts"]*(1 if name in POLICIES else 5))
            if arm == "paired_time":
                same(rec["windows"][0], rec["windows"][1])
                check(all(rec["pairs"] <= a <= b for a, b in zip(
                    rec["windows"], cohorts["original"][name]["windows"], strict=True
                )), "No common observation or longer matched follow-up")
            if name not in CATEGORIES:
                same(rec["starts"], 60)
                by_task(rec, d["columns"])
            for suite, n in zip(APPEARANCES, rec["windows"], strict=True):
                values = rec[suite]
                check_values(values)
                for k, v in all_values(values).items():
                    same(v, values[k])
                if name not in CATEGORIES:
                    i = APPEARANCES.index(suite)
                    for k, col in zip(d["columns"], zip(*rec["by_task"][i], strict=True), strict=True):
                        same(mean(col), values[k])
                    if arm == "original":
                        reference = m[name + "/" + suite]
                        same(n, reference["total"])
                        for k in d["columns"]:
                            same(values[k], reference["all"]["values"][k])
            for k, v in rec["delta"].items():
                same(v, rec["ood"][k] - rec["idb"][k])
            check_values(rec["delta"])
        for parts in (POLICIES, CATEGORIES):
            same(sum(group[k]["pairs"] for k in parts), total["pairs"])
            for i, suite in enumerate(APPEARANCES):
                same(sum(group[k]["windows"][i] for k in parts), total["windows"][i])
                for field in d["columns"]:
                    same(total[suite][field], sum(group[k][suite][field]*group[k]["pairs"]
                                                   for k in parts)/total["pairs"])
        p = total["delta"]
        print(f"{arm:<16} Variant minus base, {p['local_forecast']:+.3f} px absolute, "
              f"{p['local_gain']:+.3f} vs lookup, {p['local_fit']:+.3f} vs fitted reference")


if __name__ == "__main__":
    verify_appearance()
