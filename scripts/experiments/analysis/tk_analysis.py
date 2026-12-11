"""TK1 (pre-registered 2026-11-25 before any data): telekinesis futures. Real renders where the arm stays still and
only the black bowl moves 15 cm (tk_pz: up; tk_pzpy: up and +y); reference tk_still (same zero-motion commands, bowl
still). Does the action expert read object motion (moves the arm with / toward it), or only the imagined arm?

    python tk_analysis.py <out json> <n_boot> <unused> <sweep out dir>

disp(c) = sum over the 32 decoded commands of the xyz position command (controller units; 1 unit ~ 2.3 cm from O1b).
d(name) = disp(name) - disp(tk_still), same scene, same sigma. along(name) = d . unit(bowl direction).
PRIMARY (sigma 0.5): mean over scenes of the mean of along(tk_pz) and along(tk_pzpy); 95% CI by bootstrap over
scenes. PRESENT: CI > 0 and est >= 1.0 unit. ABSENT: CI inside (-1.0, 1.0). Else INCONCLUSIVE.
Descriptive: |d| per name, along per name, still vs native displacement, gripper close rate per condition, sigma
0.3 and 1.0 (1.0 must equal native: checked).
"""
import json
import sys
from pathlib import Path

import numpy as np

SESOI = 1.0
TK = ("tk_pz", "tk_pzpy")


def disp(c):
    return np.asarray(c, float)[:, :3].sum(0)


def closes(c):
    return bool((np.asarray(c)[:, 6] > 0).any())


def load(run, sigma):
    rows = []
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            a = {k.replace("__", "/"): z[k] for k in z.files}
        if f"scripted/tk_still/s{sigma:g}" not in a:
            continue
        still = a[f"scripted/tk_still/s{sigma:g}"]
        row = {"scene": f.name.split("__")[0], "native": a["base"], "still": still}
        for n in TK:
            path = a[f"object/{n}"]
            u = path[-1] / np.linalg.norm(path[-1])
            d = disp(a[f"scripted/{n}/s{sigma:g}"]) - disp(still)
            row[n] = {"d": d, "along": float(d @ u), "cmd": a[f"scripted/{n}/s{sigma:g}"]}
        rows.append(row)
    if not rows:
        raise SystemExit(f"no tk arrays at sigma {sigma} under {run}")
    return rows


def boot(x, nb):
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    reps = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(nb)]
    return {"est": float(x.mean()), "ci95": np.quantile(reps, [0.025, 0.975]).tolist(), "n": len(x)}


def analyze(rows, nb):
    pooled = boot([np.mean([r[n]["along"] for n in TK]) for r in rows], nb)
    lo, hi = pooled["ci95"]
    call = ("PRESENT" if lo > 0 and pooled["est"] >= SESOI else "ABSENT" if -SESOI < lo and hi < SESOI
            else "INCONCLUSIVE")
    return {"primary": pooled | {"call": call},
            "along": {n: boot([r[n]["along"] for r in rows], nb) for n in TK},
            "abs_d": {n: boot([np.linalg.norm(r[n]["d"]) for r in rows], nb) for n in TK},
            "mean_d": {n: np.mean([r[n]["d"] for r in rows], 0).tolist() for n in TK},
            "still_minus_native": boot([np.linalg.norm(disp(r["still"]) - disp(r["native"])) for r in rows], nb),
            "close_rate": {"native": float(np.mean([closes(r["native"]) for r in rows])),
                           "still": float(np.mean([closes(r["still"]) for r in rows])),
                           **{n: float(np.mean([closes(r[n]["cmd"]) for r in rows])) for n in TK}}}


def selftest():
    rng = np.random.default_rng(0)

    def rows(gain):
        out = []
        for i in range(40):
            still = rng.normal(0, 0.02, (32, 7))
            r = {"scene": f"s{i}", "native": still, "still": still}
            for n, u in zip(TK, ([0, 0, 1.0], [0, 0.7071, 0.7071])):
                cmd = still.copy()
                cmd[:, :3] += gain * np.asarray(u) / 32 + rng.normal(0, 0.02, (32, 3))
                d = disp(cmd) - disp(still)
                r[n] = {"d": d, "along": float(d @ np.asarray(u)), "cmd": cmd}
            out.append(r)
        return out
    assert analyze(rows(4.0), 300)["primary"]["call"] == "PRESENT"
    assert analyze(rows(0.0), 300)["primary"]["call"] == "ABSENT"
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = {f"sigma{s:g}": analyze(load(run, s), nb) for s in (0.5, 0.3)}
    sig1 = load(run, 1.0)
    R["sigma1_equals_native"] = all(np.array_equal(r["still"], r["native"]) and
                                    all(np.array_equal(r[n]["cmd"], r["native"]) for n in TK) for r in sig1)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
