"""Check transferred single-view detectors, combinations and clustered totals."""
from __future__ import annotations

from hashlib import sha256
import json

from audit import ROOT, check, check_interval, read, same

DESIGN = "8dc46c35a5764207c2d855e75952ff13559ac0a8f59379366e4aac73919e4a32"
COMMITMENT = "6108b8487009cb889edb4b92f1bcd75e72ef25f932a10266758f3ee7ffb37f4a"
FIELDS = ["n", "success", "exact", "timeout", "earlier", "loss", "early_any"]


def checks(t, full=False):
    n = t["n"]
    s = t["success"]
    check(all(type(v) is int and v >= 0 for v in t.values()), "Invalid camera table")
    check(0 <= t["exact"] <= t["ordered"] <= s <= n, "Impossible order count")
    check(t["timeout"] <= n - s, "Invalid timeout count")
    same(t["exact"] + t["negative"] + t["reverse"] + t["premature"], s)
    same(t["missed"], s - t["exact"] + t["timeout"])
    same(t["loss"], t["missed"] + t["earlier"])
    check(t["earlier"] <= t["early_any"] <= n, "Early alarm count out of range")
    if full:
        same(t["terminal"], t["exact"] + t["premature"])
        check(t["ordered"] + t["same_step"] <= s, "Step count cannot include ties twice")
        check(t["clean_success"] <= t["last_only"] <= t["exact"], "Clean count")
        check(t["timeout"] <= t["timeout_any"] <= n - s, "Timeout count")
        check(t["photos"] >= 9*n and t["dense_early"] <= 8*n, "Bad visual timing")
        check(t["dense_early"] <= t["false_last9"] <= t["dense_early"] + n-s,
              "False alarm outside observed frames")


def choice(x):
    same(x["partition"]["train"]["episodes"], 400)
    same(x["partition"]["train"]["success"], 339)
    same(x["partition"]["tune"]["episodes"], 200)
    same(x["partition"]["tune"]["success"], 167)
    same(sum(t["starts"] for t in x["partition"].values()), 60)
    same(sum(t["rows"] for t in x["partition"].values()), 22042)
    check(x["source"]["VIEWS18.md"] == DESIGN, "Unexpected camera design")
    check(x["old_overlap"] == [0, 0], "Development photos cross the split")
    trials = x["trials"]
    for t in trials.values():
        checks(t["counts"])
        same(t["counts"]["n"], 200)
        same(t["counts"]["success"], 167)
        check(1 < t["candidates"] <= 601, "Unexpected decision partitions")
        check(set(t["pool"]) <= x["models"].keys(), "Missing camera model")
    scores = {r: sum(trials[k + "-" + r]["counts"]["loss"] for k in ("f", "w", "fw"))
              for r in ("a-500", "a-1500")}
    check(x["search"] == scores, "Changed checkpoint costs")
    pick = min(scores, key=lambda k: (scores[k], int(k.split("-")[1]), k))
    methods = {"front": "f", "wrist": "w", "both": "fw",
               "same_size_1": "fw1", "same_size_2": "fw2"}
    check(x["selected"] == {**{k: v+"-"+pick for k, v in methods.items()}, "v01": "v01", "v23": "v23"},
          "Different model selection")
    pools = {k: trials[v]["pool"] for k, v in x["selected"].items()}
    for k in ("front", "wrist"):
        check([x["models"][m]["seed"] for m in pools[k]] == [1801, 1807], "Different seeds")
        for m in pools[k]:
            check(x["models"][m]["view"] == k, "Wrong camera")
    check(pools["both"] == pools["front"] + pools["wrist"], "Unmatched fusion")
    for j in (1, 2):
        check(pools["same_size_" + str(j)] == [pools[k][j-1] for k in ("front", "wrist")],
              "Unmatched two-network control")


def verify_data(d, panel):
    n = 100*d["slots"]
    same(d["checked"], 2*n)
    same(panel["sample"]["episodes"], n)
    check(d["assignment"] == panel["allocation"], "Panel changed")
    check(d["selection_digest"] == COMMITMENT, "Missing lock")
    canonical = json.dumps(d["design"], sort_keys=True, indent=1, allow_nan=False).encode() + b"\n"
    check(sha256(canonical).hexdigest() == COMMITMENT, "Selection content changed")
    choice(d["design"])
    check(d["block_fields"] == FIELDS, "Bad camera block dimensions")
    all_methods = d["results"]
    check(set(all_methods) == set(d["design"]["selected"]) | {"v01_original", "v23_original"},
          "Missing method")
    front = all_methods["front"]["overall"]
    for k, rep in all_methods.items():
        t = rep["overall"]
        checks(t, True)
        same(t["n"], n)
        same(t["photos"], front["photos"])
        same(t["success"], panel["sample"]["success"])
        for name, count in (("task", 10), ("policy", 5), ("suite", 2)):
            parts = rep["by"][name]
            same(len(parts), count)
            for label, item in parts.items():
                checks(item, True)
                same(item["n"], n//count)
                if name == "policy":
                    same(item["success"], panel["sample"]["per_policy"][label])
            for field in t:
                same(sum(part[field] for part in parts.values()), t[field])
        blocks = rep["blocks"]
        same(len(blocks), n//10)
        check(all(row[0] == 10 and len(row) == len(FIELDS) for row in blocks), "Incomplete start")
        check([row[:2] for row in blocks] == [row[:2] for row in all_methods["front"]["blocks"]],
              "Different starts")
        for j, field in enumerate(FIELDS):
            same(sum(row[j] for row in blocks), t[field])
            for task in range(10):
                sub = blocks[task*d["slots"]:(task+1)*d["slots"]]
                same(sum(row[j] for row in sub), rep["by"]["task"][str(task)][field])
        if k == "front":
            continue
        for field in FIELDS[2:]:
            denom = {"exact": t["success"], "timeout": n-t["success"]}.get(field, n)
            values = d["comparisons_to_front"][k][field]
            same(values["delta"], 100*(t[field] - front[field])/denom)
            for name in (["tasks"] if d["slots"] == 1 else ["tasks", "starts"]):
                check_interval(values[name])
    q = d["exchanged"]
    same(q["initial"], all_methods["both"]["overall"]["exact"])
    same(q["eligible"], front["success"])
    for k in ("front", "wrist"):
        check(0 <= q[k]["retained"] <= min(q[k]["pattern"], q["initial"]), "Bad retained pairs")
        check(q[k]["pattern"] <= q[k]["ordered"], "Bad mixed pairs")
    check(q["front"]["ordered"] + q["wrist"]["ordered"] <= q["eligible"], "Order contradiction")
    delta = {k: v["delta"] for k, v in d["comparisons_to_front"]["both"].items()}
    lower = delta["loss"] < 0
    better = lower and delta["exact"] > 0 and delta["earlier"] <= 0 and delta["timeout"] <= 0
    check(d["decision"] == {"lower_loss": lower, "confirms": better}, "Incorrect decision")


def verify_cameras():
    d = read("cameras")
    verify_data(d, read("reserved"))
    from verify_tables import tables, verify
    design = d["design"]
    dev = tables("CAMERAS.md")[0]
    keys = ["front", "wrist", "both", "same_size_1", "same_size_2", "v01", "v23"]
    for k, row in zip(keys, dev, strict=True):
        trial = design["trials"][design["selected"][k]]
        t = trial["counts"]
        verify(row, t["exact"], t["earlier"], t["timeout"], t["loss"], trial["cut"])
    raw = (ROOT / "numbers" / "reserved.json").read_bytes().replace(b"\r\n", b"\n")
    check(d["availability"] == sha256(raw).hexdigest(), "Physical record changed")
    print("Camera check     Checked matched views, selection and every start, task and policy")


if __name__ == "__main__":
    verify_cameras()
