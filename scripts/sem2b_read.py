"""SEM2b read (tasks/corr2.md): target presence (N1: T vs O) and arm appearance (N2: a vs c), present x future, on
Fast-WAM IDM. Cells (clip suffix): O0F0 "", and per edit x: "_O0F1x", "_O1F0x", "_O1F1x". Primaries per property:
C = toward(O1F1 edit) - toward(O1F1 control); M = M(edit) - M(control), M(x) = mean(O0F1x, O1F0x) - mean(O0F0, O1F1x).
SESOI 0.05, sem1_read's bootstrap over tasks. Reproduction check first: E7's used starts, O0F0 toward within 0.03.

  python sem2b_read.py SEM2B_DIR E7_ID_ROWS_JSON   -> json on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

from sem1_read import boot, endpoint_cm, seed_floor_cm, toward, verdict
from sem2a_read import attenuation

PROPS = {"N1": ("T", "O"), "N2": ("a", "c")}
TOL, SESOI = 0.03, 0.05


def mismatch(t, x):
    return (t[f"O0F1{x}"] + t[f"O1F0{x}"]) / 2 - (t["O0F0"] + t[f"O1F1{x}"]) / 2


def units(folder, rows):
    out = []
    for row in rows:
        if "rejected" in row:
            continue
        t = {"O0F0": toward(row, "")}
        t |= {f"{c}{x}": toward(row, f"_{c}{x}") for x in "TOac" for c in ("O0F1", "O1F0", "O1F1")}
        u = {"unit": row["unit"], "task": row["base_task"], **{f"toward_{k}": v for k, v in t.items()},
             "seed_floor_cm": seed_floor_cm(row, "")}
        for p, (e, c) in PROPS.items():
            u[f"C_{p}"] = t[f"O1F1{e}"] - t[f"O1F1{c}"]
            u[f"M_{p}"] = mismatch(t, e) - mismatch(t, c)
        for x in "TOac":
            u[f"dF_{x}"] = t[f"O0F1{x}"] - t["O0F0"]
            u[f"endpoint_cm_O0F1{x}"] = endpoint_cm(row, f"_O0F1{x}", "")
            u[f"vae_ratio_O0F1{x}"] = attenuation(folder, row, f"_O0F1{x}")
        out.append(u)
    return out


def main(folder, e7_path):
    us = units(folder, json.loads((Path(folder) / "rows.json").read_text())["rows"])
    ref = [r for r in json.loads(open(e7_path).read())["rows"] if "rejected" not in r]
    e7_t = float(np.mean([toward(r, "") for r in ref]))
    same = sorted(u["unit"] for u in us) == sorted(r["unit"] for r in ref)
    t = float(np.mean([u["toward_O0F0"] for u in us]))
    out = {"starts": len(us), "repro": {"same_starts": same, "toward_O0F0": t, "e7_toward": e7_t,
                                        "pass": same and abs(t - e7_t) <= TOL}}
    if out["repro"]["pass"]:
        names = {"N1": ("needs the target", "follows more without the target", "follows without the target"),
                 "N2": ("followed less with a tinted arm", "followed more with a tinted arm", "ignores arm colour")}
        for p, (below, above, absent) in names.items():
            c, m = boot(us, f"C_{p}"), boot(us, f"M_{p}")
            out[p] = {"C": c, "C_verdict": verdict(c, SESOI, below if c[0] < 0 else above, absent, True),
                      "M": m, "M_verdict": verdict(m, SESOI, "followed less" if m[0] < 0 else "followed more",
                                                   "no mismatch effect", True)}
        out["context"] = {k: boot(us, k) for k in us[0] if k not in ("unit", "task") and not k[:2] in ("C_", "M_")}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
