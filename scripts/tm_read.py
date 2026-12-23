"""TM1 / TM2 read (tasks/corr2.md): a chunk of H control steps under timing-shifted scripted futures (TM1: LingBot-VA,
tm_scripted.py, H = 12; TM2: Fast-WAM IDM, sem1_scripted_edits.py --timing, H = 32). H is read from the rows.

Per used start, the executed separation at control step t for clip X: sep_X(t) = mean over action seeds of
[shift_B_X(t) - shift_A_X(t)] / [scripted shift_B(H) - scripted shift_A(H)] (1 = as far apart as the scripted runs
end). Cells (clip suffix): normal "", early "_early" (there by the middle frame), late "_late" (moves after it). 95%
bootstrap over tasks with their starts, 10,000 draws (sem1_read.boot); starts whose scripted runs separate by less
than 0.2 of the objects' separation are excluded (LB1's rule).

Gate G = sep_normal(H): CI lower end > 0.05 -> follows (as LB1); the rest is read only then.
Primary tau = sep_early(H/2) - sep_late(H/2), SESOI 0.10, two-sided: CI above 0.10 -> "reads timing"; below -0.10 ->
"reads timing, reversed"; inside +-0.10 -> "timing not read".
Secondary E = sep_early(H) - sep_normal(H) and L = sep_late(H) - sep_normal(H), SESOI 0.10, two-sided: inside ->
"same distance"; outside -> "distance differs".

  python tm_read.py TM1_DIR   -> json on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

from sem1_read import boot, verdict

CELLS = {"normal": "", "early": "_early", "late": "_late"}
MIN_SCRIPTED, SESOI_G, SESOI = 0.2, 0.05, 0.10


def horizon(row):
    return len(row["scripted_axis_m"][row["labels"][0]]) - 1


def scripted(row, t=None):
    a, b = row["labels"]
    t = horizon(row) if t is None else t
    return row["scripted_axis_m"][b][t] - row["scripted_axis_m"][a][t]


def sep(row, suffix, t):
    a, b = row["labels"]
    return float(np.mean([s["axis_m"][b + suffix][t] - s["axis_m"][a + suffix][t]
                          for s in row["seeds"].values()])) / scripted(row)


def units(rows):
    out = []
    for row in rows:
        if "rejected" in row:
            continue
        sep0 = row["approach"][row["labels"][0]]["target_xy_separation_m"]
        h = horizon(row)
        m = h // 2
        u = {"unit": row["unit"], "task": row["base_task"], "scripted_share": scripted(row) / sep0,
             f"scripted_shown_{m}": scripted(row, m) / scripted(row)}
        u |= {f"sep_{c}_{t}": sep(row, s, t) for c, s in CELLS.items() for t in (h // 4, m, 3 * h // 4, h)}
        u |= {"tau": u[f"sep_early_{m}"] - u[f"sep_late_{m}"], "E": u[f"sep_early_{h}"] - u[f"sep_normal_{h}"],
              "L": u[f"sep_late_{h}"] - u[f"sep_normal_{h}"]}
        out.append(u)
    return out


def main(folder):
    rows = json.loads((Path(folder) / "rows.json").read_text())["rows"]
    every = units(rows)
    us = [u for u in every if u["scripted_share"] >= MIN_SCRIPTED]
    out = {"starts": len(us), "excluded_small_scripted": [u["unit"] for u in every if u not in us],
           "rejected": [r["unit"] for r in rows if "rejected" in r]}
    hs = {horizon(r) for r in rows if "rejected" not in r}
    if len(hs) != 1:
        raise ValueError(f"Rows mix chunk lengths {hs}")
    g = boot(us, f"sep_normal_{hs.pop()}")
    out.update(G=g, gate=verdict(g, SESOI_G, "follows the scripted future", "does not follow", False))
    if out["gate"] == "follows the scripted future":
        tau, e, late = boot(us, "tau"), boot(us, "E"), boot(us, "L")
        out.update(tau=tau, timing=verdict(tau, SESOI, "reads timing" if tau[0] > 0 else "reads timing, reversed",
                                           "timing not read", True),
                   E=e, early_distance=verdict(e, SESOI, "distance differs", "same distance", True),
                   L=late, late_distance=verdict(late, SESOI, "distance differs", "same distance", True))
    out["context"] = {k: boot(us, k) for k in us[0] if k not in ("unit", "task")}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
