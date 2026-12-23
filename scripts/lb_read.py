"""LB1 read (tasks/corr2.md): LingBot-VA under E7's scripted futures (lb_scripted.py).

Per used start, follow_X = [shift(B_X) - shift(A_X)] / [scripted shift(B) - scripted shift(A)], the mean over action
seeds: the share of the scripted runs' own 12-step separation along the pair axis that the 12 executed controls
reproduce (1 = as far apart as the scripted runs). Starts whose scripted runs separate by less than MIN_SCRIPTED of
the objects' separation are excluded. Cells (clip suffix): O0F0 "", O0F1 "_dim", O1F0 "_odim", O1F1 "_odim_dim",
slow "_slow". 95% bootstrap over tasks with their starts, 10,000 draws (sem1_read.boot).

Gate P = follow(O0F0): CI above SESOI -> "follows the scripted future"; the rest is read only then.
dT = follow - follow_slow (SESOI 0.10, one-sided), Lc = follow(O1F1) - follow(O0F0) and
M = mean(O0F1, O1F0) - mean(O0F0, O1F1) (SESOI 0.05, two-sided), with SEM1 / SEM2a's verdicts.

  python lb_read.py LB1_DIR   -> json on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

from sem1_read import boot, endpoint_cm, seed_floor_cm, verdict

CELLS = {"O0F0": "", "O0F1": "_dim", "O1F0": "_odim", "O1F1": "_odim_dim", "slow": "_slow"}
MIN_SCRIPTED, SESOI, SESOI_T = 0.2, 0.05, 0.10


def scripted(row):
    """The scripted runs' 12-step separation along the pair axis (m)."""
    a, b = row["labels"]
    return row["scripted_shift_m"][b] - row["scripted_shift_m"][a]


def follow(row, suffix):
    a, b = row["labels"]
    s = [seed["axis_shift_m"] for seed in row["seeds"].values()]
    return float(np.mean([x[b + suffix] - x[a + suffix] for x in s])) / scripted(row)


def units(rows):
    out = []
    for row in rows:
        if "rejected" in row:
            continue
        sep = row["approach"][row["labels"][0]]["target_xy_separation_m"]
        f = {c: follow(row, s) for c, s in CELLS.items()}
        u = {"unit": row["unit"], "task": row["base_task"], "scripted_share": scripted(row) / sep,
             **{f"follow_{c}": v for c, v in f.items()},
             "toward_share": f["O0F0"] * scripted(row) / sep,
             "dT": f["O0F0"] - f["slow"], "Lc": f["O1F1"] - f["O0F0"],
             "M": (f["O0F1"] + f["O1F0"]) / 2 - (f["O0F0"] + f["O1F1"]) / 2,
             "dL": f["O0F1"] - f["O0F0"], "dO": f["O1F0"] - f["O0F0"], "seed_floor_cm": seed_floor_cm(row, "")}
        u["native_endpoint_cm"] = float(np.mean([np.linalg.norm(np.subtract(seed["endpoint_m"][lab],
                                                                            seed["endpoint_m"]["native"]))
                                                 for seed in row["seeds"].values() for lab in row["labels"]])) * 100
        u |= {f"endpoint_cm_{c}": endpoint_cm(row, s, "") for c, s in CELLS.items() if s}
        out.append(u)
    return out


def main(folder):
    rows = json.loads((Path(folder) / "rows.json").read_text())["rows"]
    every = units(rows)
    us = [u for u in every if u["scripted_share"] >= MIN_SCRIPTED]
    out = {"starts": len(us), "excluded_small_scripted": [u["unit"] for u in every if u not in us],
           "rejected": [r["unit"] for r in rows if "rejected" in r]}
    p = boot(us, "follow_O0F0")
    out.update(P=p, gate=verdict(p, SESOI, "follows the scripted future", "does not follow", False))
    if out["gate"] == "follows the scripted future":
        dt, lc, m = boot(us, "dT"), boot(us, "Lc"), boot(us, "M")
        out.update(dT=dt, T=verdict(dt, SESOI_T, "slowed video followed less", "speed not read", False),
                   Lc=lc, L=verdict(lc, SESOI, "sensitive", "ignores consistent lighting", True), M=m,
                   mismatch=verdict(m, SESOI, "followed less" if m[0] < 0 else "followed more", "no mismatch effect",
                                    True))
    out["context"] = {k: boot(us, k) for k in us[0] if k not in ("unit", "task")}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
