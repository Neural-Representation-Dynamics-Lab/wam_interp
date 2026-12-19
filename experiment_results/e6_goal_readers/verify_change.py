"""Offline checks for both simulator-anchored estimates."""
from __future__ import annotations

from hashlib import sha256

from audit import ROOT, check, check_interval, ratio, read, same
from verify_controls import walk

FIELDS = ("events", "calls", "missed", "tp", "fp", "n", "errors", "gains", "losses",
          "gains_identified", "losses_identified", "wrong_gain", "wrong_loss")


def selection(dev, relative):
    source = "temporal_reader.py" if relative else "change_reader.py"
    code = (ROOT / source).read_bytes().replace(b"\r\n", b"\n")
    check(sha256(code).hexdigest() == dev["code"], "Change reader code mismatch")
    trials = dev["trials"]
    same(len(trials), 12)
    for r in trials.values():
        check(0 <= r["true"] <= min(304, r["calls"]), "Impossible training TP")
        same(r["f1"], 2*r["true"]/(304+r["calls"]))
        same(r["precision"], r["true"]/r["calls"])
        check(0 <= r["ap"] <= 1 and 0 <= r["brier"] <= 1, "Invalid training metric")
        if relative:
            a = r["conservative"]
            if a["cut"] is None:
                same(a["calls"], 0)
            else:
                check(a["calls"] >= 10 and a["true"]*10 >= 9*a["calls"], "Low training precision")

    def best(*families):
        def key(k):
            r = trials[k]
            return -r["f1"], -r["ap"], r["brier"], k
        return min((k for k in trials if k.split("-")[0] in families), key=key)

    if relative:
        chosen = dev["chosen"]
        check(chosen["temporal"] == best("two", "three"), "Selection changed")
        for control in ("endpoint", "differences"):
            check(chosen[control] == best(control), "Ablation selection changed")
    else:
        same(dev["changes"], 304)
        same(dev["n"], 26370)
        check(best("minimal", "small", "all") == dev["winner"], "Opening selection changed")
        check(best("direct") == dev["direct"], "Direct selection changed")


def metrics(r):
    for name in FIELDS:
        check(isinstance(r[name], int) and 0 <= r[name] <= r["n"], "Invalid transition count")
    same(r["events"], r["gains"] + r["losses"])
    same(r["events"], r["tp"] + r["missed"])
    same(r["calls"], r["tp"] + r["fp"])
    same(r["tp"], r["gains_identified"] + r["losses_identified"])
    same(r["fp"], r["wrong_gain"] + r["wrong_loss"])
    same(r["errors"], r["fp"] + r["missed"])
    same(r["f1"], ratio(2*r["tp"], r["events"] + r["calls"]))
    same(r["precision"], ratio(r["tp"], r["calls"]))
    same(r["recall"], ratio(r["tp"], r["events"]))
    if "brier" in r:
        same(r["brier"], (r["squared"] - 2*r["mass_change"] + r["events"])/r["n"])
    if "classification" in r:
        event = r["classification"]["change_detection"]
        same(event["tp"], r["tp"])
        same(event["fp"], r["fp"])
        same(event["fn"], r["missed"])


def ranks(blocks, result, cut):
    if blocks is None:
        return
    prev = 2
    n = pos = above = right = 0
    ap = change_mass = square = 0.
    for p, size, changes in blocks:
        check(0 <= p < prev and p <= 1 and 0 <= changes <= size, "Invalid score block")
        n += size
        pos += changes
        ap += changes*pos/n
        square += size*(p*p)
        change_mass += changes*p
        prev = p
        if p >= cut:
            above += size
            right += changes
    same(n, result["n"])
    same(pos, result["events"])
    same(above, result["calls"])
    same(right, result["tp"])
    same(ap/pos, result["ap"])
    same(square/n, result["squared"]/n)
    same(change_mass, result["mass_change"])


def account(panel, reference, base, relative, cut):
    n = reference["conditions"]
    same(panel["n"], n)
    same(panel["episodes"], reference["cases"])
    same(panel["starts"], reference["starts"])
    for record in panel["checks"].values():
        same(sum(record[k] for k in ("pass", "failed", "unsupported")), 190)
        check(record["older"] >= record["pass"], "Additional checks cannot create eligibility")
    passes = []
    for view, data in panel["views"].items():
        overall = data["overall"]
        primary = overall["temporal" if relative else "winner"]
        for r in overall.values():
            metrics(r)
            same(r["n"], n)
            same(r["events"], reference["changes"])
        for old, label in (("locked", "selected"), ("vote", "vote")):
            raw = reference["overall"][label][view]["change_detection"]
            for field in ("tp", "fp"):
                same(overall[old][field], raw[field])
        same(overall["persistence"]["errors"], reference["changes"])
        same(overall["persistence"]["calls"], 0)
        if relative:
            earlier = base["views"][view]["overall"]["winner"]
            for name in FIELDS:
                same(overall["anchored"][name], earlier[name])
            ok = primary["errors"] < reference["changes"] and primary["f1"] > earlier["f1"]
        else:
            bound = min(overall["vote"]["errors"], reference["changes"])
            ok = primary["errors"] < bound and primary["f1"] > overall["locked"]["f1"]
        if view != "imag":
            passes.append(ok)
        ranks(data["ranks"], primary, cut)
        groups = data["groups"]
        for dim, size in (("model", 5), ("suite", 2), ("appearance", 4)):
            sections = [v for key, v in groups.items() if key.startswith(dim + "/")]
            if dim == "appearance" and not sections:
                continue
            same(len(sections), size)
            for rule in sections[0]:
                for sub in sections:
                    metrics(sub[rule])
                for field in FIELDS:
                    same(overall[rule][field], sum(s[rule][field] for s in sections))
        if data["boot"]:
            for b in data["boot"].values():
                for other in b["changes"].values():
                    for interval in other.values():
                        check_interval(interval)
    check(len(passes) == 2 and all(passes) == panel["passed"], "Incorrect change-reader comparison")


def verify_change():
    anchor = read("anchor-reader")
    second = read("relative-reader")
    check(second["development"]["prior"] == anchor["lock"], "Base reader changed")
    for pack, later in ((anchor, False), (second, True)):
        dev = pack["development"]
        selection(dev, later)
        selected = dev["chosen"]["temporal"] if later else dev["winner"]
        walk(pack)
        for name, ref in (("earlier", "retrospective"), ("new", "prospective")):
            account(pack["summary"][name], read(ref), anchor["summary"][name], later, dev["trials"][selected]["cut"])
    print("Known opening    Verified two exploratory change estimates on simulator controls")


if __name__ == "__main__":
    verify_change()
