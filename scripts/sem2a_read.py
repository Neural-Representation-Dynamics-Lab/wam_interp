"""SEM2a read (tasks/corr2.md): present x future lighting on Fast-WAM IDM. Cells (clip suffix): O0F0 "", O0F1 "_dim",
O1F0 "_odim", O1F1 "_odim_dim". Primaries: Lc = toward(O1F1) - toward(O0F0) and M = mean(O0F1, O1F0) -
mean(O0F0, O1F1), SESOI 0.05, sem1_read's bootstrap over tasks. Reproduction checks first: E7's used starts, O0F0 toward
within 0.03 of E7's, O0F1 - O0F0 within 0.03 of SEM1's.

  python sem2a_read.py SEM2A_DIR E7_ID_ROWS_JSON SEM1_ROWS_JSON   -> json on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

from sem1_read import boot, endpoint_cm, seed_floor_cm, toward, verdict

CELLS = {"O0F0": "", "O0F1": "_dim", "O1F0": "_odim", "O1F1": "_odim_dim"}
TOL, SESOI = 0.03, 0.05


def attenuation(folder, row, suffix):
    """Mean over seeds of ||z(B) - z(A)|| on latent frames 1+ for the clips label + suffix, relative to the unedited."""
    a, b = row["labels"]
    r = []
    for seed in row["seeds"]:
        with np.load(Path(folder) / row["unit"] / f"seed_{seed}.npz") as z:
            d = lambda s: np.linalg.norm(z[f"{b}{s}_future"][:, :, 1:] - z[f"{a}{s}_future"][:, :, 1:])
            r.append(d(suffix) / d(""))
    return float(np.mean(r))


def units(folder, rows):
    out = []
    for row in rows:
        if "rejected" in row:
            continue
        t = {c: toward(row, s) for c, s in CELLS.items()}
        u = {"unit": row["unit"], "task": row["base_task"], **{f"toward_{c}": v for c, v in t.items()},
             "Lc": t["O1F1"] - t["O0F0"], "M": (t["O0F1"] + t["O1F0"]) / 2 - (t["O0F0"] + t["O1F1"]) / 2,
             "dL": t["O0F1"] - t["O0F0"], "dO": t["O1F0"] - t["O0F0"], "seed_floor_cm": seed_floor_cm(row, ""),
             "vae_ratio_F1": attenuation(folder, row, "_dim"), "vae_ratio_O1F1": attenuation(folder, row, "_odim_dim")}
        u |= {f"endpoint_cm_{c}": endpoint_cm(row, s, "") for c, s in CELLS.items() if s}
        out.append(u)
    return out


def main(folder, e7_path, sem1_path):
    us = units(folder, json.loads((Path(folder) / "rows.json").read_text())["rows"])
    ref = [r for r in json.loads(open(e7_path).read())["rows"] if "rejected" not in r]
    sem1 = [r for r in json.loads(open(sem1_path).read())["rows"] if "rejected" not in r]
    e7_t = float(np.mean([toward(r, "") for r in ref]))
    sem1_dl = float(np.mean([toward(r, "_dim") - toward(r, "") for r in sem1]))
    same = sorted(u["unit"] for u in us) == sorted(r["unit"] for r in ref)
    t = float(np.mean([u["toward_O0F0"] for u in us]))
    dl = float(np.mean([u["dL"] for u in us]))
    out = {"starts": len(us), "repro": {"same_starts": same, "toward_O0F0": t, "e7_toward": e7_t, "dL": dl,
                                        "sem1_dL": sem1_dl,
                                        "pass": same and abs(t - e7_t) <= TOL and abs(dl - sem1_dl) <= TOL}}
    if out["repro"]["pass"]:
        lc, m = boot(us, "Lc"), boot(us, "M")
        out.update(Lc=lc, L=verdict(lc, SESOI, "sensitive", "ignores consistent lighting", True), M=m,
                   mismatch=verdict(m, SESOI, "followed less" if m[0] < 0 else "followed more", "no mismatch effect",
                                    True),
                   context={k: boot(us, k) for k in us[0] if k not in ("unit", "task", "Lc", "M")})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
