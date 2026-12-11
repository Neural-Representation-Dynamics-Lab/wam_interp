"""SEM1 read (tasks/corr2.md). Per used start, toward_X = shift(B_X) - shift(A_X) as a share of the two objects'
separation, the mean over action seeds. Primaries: dT = toward - toward_slow (SESOI 0.10) and dL = toward_dim - toward
(SESOI 0.05), 95% bootstrap over tasks with their starts, 10,000 draws. With E7's rows.json, the reproduction check
first: the same used starts, and the unedited toward within 0.03 of E7's.

  python sem1_read.py SEM1_ROWS_JSON E7_ID_ROWS_JSON   -> json on stdout
"""
import json
import sys

import numpy as np


def toward(row, suffix):
    """Mean over seeds of shift(B) - shift(A) for the clips named label + suffix, as a share of the separation."""
    a, b = row["labels"]
    s = [seed["axis_shift_m"] for seed in row["seeds"].values()]
    return float(np.mean([x[b + suffix] - x[a + suffix] for x in s])) / row["approach"][a]["target_xy_separation_m"]


def endpoint_cm(row, x, y):
    """Mean over seeds and both labels of the endpoint distance between clips label + x and label + y, in cm."""
    e = [np.linalg.norm(np.subtract(seed["endpoint_m"][lab + x], seed["endpoint_m"][lab + y]))
         for seed in row["seeds"].values() for lab in row["labels"]]
    return 100 * float(np.mean(e))


def seed_floor_cm(row, suffix):
    """Endpoint distance between the two action seeds under the same clips (both labels), in cm."""
    s = [seed["endpoint_m"] for seed in row["seeds"].values()]
    return 100 * float(np.mean([np.linalg.norm(np.subtract(s[0][lab + suffix], s[1][lab + suffix]))
                                for lab in row["labels"]]))


def units(rows):
    out = []
    for row in rows:
        if "rejected" in row:
            continue
        t, ts, td = toward(row, ""), toward(row, "_slow"), toward(row, "_dim")
        out.append({"unit": row["unit"], "task": row["base_task"], "toward": t, "toward_slow": ts, "toward_dim": td,
                    "dT": t - ts, "dL": td - t, "dim_endpoint_cm": endpoint_cm(row, "_dim", ""),
                    "seed_floor_cm": seed_floor_cm(row, "")})
    return out


def boot(us, key, n=10000, seed=0):
    """Mean over starts and its 95% interval, resampling tasks with their starts."""
    by = {}
    for u in us:
        by.setdefault(u["task"], []).append(u[key])
    groups = list(by.values())
    rng = np.random.default_rng(seed)
    draws = [np.mean(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
             for _ in range(n)]
    return [float(np.mean([u[key] for u in us])), *np.percentile(draws, [2.5, 97.5]).tolist()]


def verdict(ci, sesoi, present, absent, two_sided):
    lo, hi = ci[1], ci[2]
    if lo > sesoi or (two_sided and hi < -sesoi):
        return present
    if lo >= -sesoi and hi <= sesoi:
        return absent
    return "inconclusive"


def main(path, e7_path):
    us = units(json.loads(open(path).read())["rows"])
    ref = [r for r in json.loads(open(e7_path).read())["rows"] if "rejected" not in r]
    e7_toward = float(np.mean([toward(r, "") for r in ref]))
    same = sorted(u["unit"] for u in us) == sorted(r["unit"] for r in ref)
    t = float(np.mean([u["toward"] for u in us]))
    out = {"starts": len(us), "repro": {"same_starts": same, "toward": t, "e7_toward": e7_toward,
                                        "pass": same and abs(t - e7_toward) <= 0.03}}
    if out["repro"]["pass"]:
        dT, dL = boot(us, "dT"), boot(us, "dL")
        out.update(dT=dT, T=verdict(dT, 0.10, "timing read", "timing not read", False),
                   dL=dL, L=verdict(dL, 0.05, "sensitive", "invariant", True),
                   context={k: boot(us, k) for k in ("toward", "toward_slow", "toward_dim", "dim_endpoint_cm",
                                                     "seed_floor_cm")})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
