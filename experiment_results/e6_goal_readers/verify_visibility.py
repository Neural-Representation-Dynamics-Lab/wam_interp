"""Validate projected-displacement splits against all paired outcomes."""
from __future__ import annotations

import hashlib

from audit import ROOT, check, read, same
from supervisor_stats import NAMES
from visible_displacement import GROUPS, contrast, tables


def verify_visibility():
    result = read("displacement")
    study = read("supervision")["studies"]
    check(result["studies"].keys() == study.keys(), "Missing reader")
    for k, v in result["public_code"].items():
        check(k in ("visible_displacement.py", "VISIBILITY_PLAN.md"), "Wrong source")
        check(hashlib.sha256((ROOT/k).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == v, "Source drift")
    for model, panels in result["studies"].items():
        check(set(panels) == {"old", "h2"}, "Need each cohort")
        for key, z in panels.items():
            ref = study[model][key]
            base = result["studies"]["qwen"][key]
            check(base["link"] == z["link"] and base["pixels"] == z["pixels"], "Unmatched positions")
            check(len(z["tasks"]) == 10, "Incomplete task set")
            quantiles = z["pixels"]
            check(len(quantiles) == 5 and 0 <= min(quantiles) and max(quantiles) <= 128*2**.5
                  and quantiles == sorted(quantiles), "Invalid distance")
            for cells in [z["total"], *z["tasks"]]:
                check(set(cells) == set(GROUPS), "Missing displacement category")
                for group in cells.values():
                    check(set(group) == set(NAMES), "Missing method")
                    expected = sum(group["margin_rule"])
                    for values in group.values():
                        check(len(values) == 4 and sum(values) == expected and
                              all(type(a) is int and a >= 0 for a in values), "Unmatched subgroups")
            for name in NAMES:
                for group in GROUPS:
                    parts = [q[group][name] for q in z["tasks"]]
                    check([sum(q) for q in zip(*parts, strict=True)] == z["total"][group][name],
                          "No matching total for task pattern")
                for t, vals in enumerate(z["tasks"]):
                    counts = [sum(a) for a in zip(*(sub[name] for sub in vals.values()), strict=True)]
                    check(counts == ref["grouped"]["task"][str(t)][name][:4], "Lost success")
                expected = contrast(z["tasks"], name)
                recorded = z["matched"][name]
                check(recorded.keys() == expected.keys(), "Conditional fields differ")
                for field in ("tasks", "small", "larger"):
                    check(recorded[field] == expected[field], "Conditional counts differ")
                # Float summation changed in Python 3.12. Counts stay exact.
                same(recorded["delta_pp"], expected["delta_pp"], tol=1e-12)
    page = (ROOT/"VISIBILITY.md").read_text(encoding="utf-8")
    check(page.count(tables(result["studies"])) == 1, "Wrong camera table")
    print("Displacement     Checked per-task center shifts and exact outcomes")


if __name__ == "__main__":
    verify_visibility()
