"""Match the rounded results tables to their full-precision aggregate records."""
from __future__ import annotations

import re

from audit import ROOT, check, read
from verify_controls import POLICIES


def tables(file):
    text = (ROOT/file).read_text(encoding="utf-8")
    out = []
    for block in text.split("\n\n"):
        if not block.startswith("|"):
            continue
        lines = block.strip().replace("**", "").replace("−", "-").splitlines()
        out.append([line.strip("|").split("|")[1:] for line in lines[2:]])
    return out


def verify(cells, *expected):
    parts = re.findall(r"[+-]?[0-9]+(?:\.[0-9]+)?", " ".join(cells).replace(",", ""))
    check(len(parts) == len(expected), f"Number of entries in {cells}")
    for raw, value in zip(parts, expected, strict=True):
        decimals = len(raw.partition(".")[2])
        tolerance = .5*10**(-decimals) + 1e-12 if decimals else 0
        check(abs(float(raw) - value) <= tolerance, f"Table reports {raw} for {value} in {cells}")


def verify_tables():
    from interval_audit import SPLITS, verify_split

    risk, motion, split, shift, readers, rules, joint = tables("RESULTS.md")
    data = read("interval-split")
    verify_split(data)
    for name, row in zip(SPLITS, split, strict=True):
        s = data[name]
        verify(row, s["windows"], s["episodes"], s["lookup"], s["forecast"],
               s["lookup"] - s["forecast"], s["local_forecast"], s["lookup"] - s["local_forecast"])
    p = read("prediction-new")["groups"]
    for name, row in zip(("openwam", "lingbot_va", "transfer", "fastwam_idm", "fasterwam",
                          "longwam_idm", "all"), risk, strict=True):
        q = p[name]["all"]
        a, b = (q["methods"][x] for x in ("tree_motion", "tree_all"))
        verify(row, q["positive"], q["n"], a["ap"], b["ap"],
               *q["change"]["ap"]["bootstrap"]["ci95"], a["brier"], b["brier"])
    m = read("motion-replication")["panels"]
    for name, row in zip((*POLICIES, "all"), motion, strict=True):
        q = m[name + "/all"]["all"]
        v = q["values"]
        verify(row, v["lookup"], v["fitted"], v["local_forecast"], v["local_gain"],
               *q["intervals"]["local_gain"]["ci95"], v["forecast"])
    sh = read("appearance")["panels"]
    a, b = sh["original"]["all"], sh["paired_time"]["all"]
    for field, row in zip(("local_forecast", "local_real", "forecast", "lookup", "fitted",
                           "local_gain", "local_fit"), shift, strict=True):
        verify(row, a["idb"][field], a["ood"][field], a["delta"][field],
               *a["intervals"][field]["ci95"], b["delta"][field], *b["intervals"][field]["ci95"])
    r = read("prospective")
    o = read("onset")["prospective"]
    limit = r["limits"]["by_group"]
    gates = r["qualification"]["selected"]
    for name, row in zip((*POLICIES, "all"), readers, strict=True):
        if name == "all":
            layout = [limit["suite/" + s][k] for s in ("idb", "ood") for k in ("execution_success", "n")]
            counts = r["profiles"]["all"]["selected"]
            gate = gates["total"]
            end = o["arms"]["selected"]
        else:
            layout = [limit[name + "/" + s]["execution_success"] for s in ("idb", "ood")]
            counts = r["profiles"]["model/" + name]["selected"]
            gate = gates["by_policy"][name]
            end = o["groups"]["model/" + name]["selected"]
        verify(row, *layout, sum(counts["real"]), *(sum(counts[k][1:3]) for k in ("real", "rt", "imag")),
               gate["pass"], gate["support"], end["fixed"]["correct"], end["success"])
    for name, row in zip(("committee", "vote", "v01", "selected", "selective"), rules, strict=True):
        q = r["overall"][name]
        x, y = q["real"]["all"], q["rt"]["all"]
        g = r["qualification"][name]["total"]
        verify(row, x["fp"], x["fn"], y["fp"], y["fn"], x["answered"] + y["answered"],
               g["original_pass"], g["original_support"], g["pass"], g["support"])
    for name, row in zip(("single", "locked", "calibrated", "proposed"), joint, strict=True):
        q = read("joint-completion")["study"]["primary"]["results"][name]
        verify(row, *(q[k] for k in ("paired_success", "final_positive", "too_early",
                                     "early_real", "early_codec", "timeout_alarm")))
    print("Results tables   Checked all seven against unrounded data")


if __name__ == "__main__":
    verify_tables()
