"""OODL1 (pre-registered 2026-11-25 before the run): an out-of-distribution LAYOUT. When the task's object is moved
sideways from where every LIBERO-Goal scene puts it, does the robot grasp where the object is (adapts) or where it
usually is (memorized)? And does the imagined arm path move with it (correspondence under OOD, D17 / D19)?

    python oodl1.py <out json> <n_boot> <unused> <compact run dir>       (selftest: <out json> named "selftest")

Run: LIBERO-Goal tasks 1 2 4 6 8 9 (tasks whose first close is on the moved object), inits 0-4, replan 8, --record,
compact; closed-loop conditions denoise:0|move=y:<d>, d in -6 -3 0 3 6 cm (the first free object of interest is moved
after reset and settles for 10 no-op steps; d = 0 runs the same settle, so it is the paired baseline). Scene = task x
init. A cell (scene x d) is EXCLUDED, and counted, when the settled move misses the commanded one by > 1.5 cm in xy
or the object's height changed by > 1 cm (blocked / tipped), or the episode has no executed close. A scene without
its d = 0 cell is dropped. (Amended 2026-12-01 after the run, before the primary: both are measured against the
scene's settled d = 0 pose, see mark_blocked; the frozen version excluded all 150 cells.)
CHECK: d = 0 success >= 0.8 (else the move / settle procedure broke the baseline -> INCONCLUSIVE). >= 20 scenes kept.

PRIMARY: adaptation slope b = sum(dg * do) / sum(do ** 2) over kept cells with d != 0; dg = EEF y at the first
executed close minus the scene's d = 0 value, do = settled object y minus the scene's d = 0 value. 95% bootstrap over
scenes, stratified by task. ADAPTS: lower >= 0.7. MEMORIZED: upper <= 0.3. PARTIAL: otherwise with lower > 0 and
upper < 1. Else INCONCLUSIVE.
SECONDARY (descriptive, listed before the run):
  S1 success per |d| (Clopper-Pearson 95% over episodes); failures split by the first close's miss (|EEF y - object
     y| > 3 cm = closed at the wrong place).
  S2 b for |d| = 3 and |d| = 6 separately.
  S3 imagination at t = 0 (probe readout; caveat: a ridge probe on latents could read object pixels as arm
     position): y displacement at +32 regressed on do for the imagined future (img), the real-frame readout (real)
     and the executed path (act). Probe gate: |b_real - b_act| <= 0.2; only then is b_img - b_act read (bootstrap).
  S4 D19 baseline: at t = 0, |y error| at +32 (cm) of img vs the nearest-similar-state and task-mean baselines (both
     blind to the object), per |d|.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

import goal_corr as G

spec = importlib.util.spec_from_file_location("tax0", Path(__file__).with_name("tax0.py"))
t0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t0)

XY_TOL, Z_TOL, MISS = 1.5, 1.0, 3.0   # cm
ALL = lambda d: True   # noqa: E731  (keep every d)


def cells_of(root: Path) -> list[dict]:
    """One row per episode: task, init, d, success, settled object y, EEF y at the first close, first-close miss."""
    rows = []
    with np.load(root / "episodes.npz") as z:
        eps = {k.rsplit("__", 1)[0]: None for k in z.files}
        data = {e: {f: z[f"{e}__{f}"] for f in ("eef", "grip", "t", "cmd")} for e in eps}
    for res in sorted(root.glob("closed_loop/*/*/libero_*.json")):
        task, cond = res.parent.parent.name, res.parent.name
        for i, tr in enumerate(json.loads(res.read_text())["tasks"][0]["trials"]):
            e = data[f"{task}__{cond}__ep{i:03d}"]
            rec = tr["object_shift"]
            close, _ = G.events(G.executed_gripper(e))
            row = {"task": task, "init": tr["initial_state_index"], "d": round(100 * rec["offset"][1], 3),
                   "object": rec["object"], "success": bool(tr["success"]), "obj_y": 100 * rec["after"][1],
                   "after": 100 * np.array(rec["after"]), "offset": 100 * np.array(rec["offset"]),
                   "id": f"{task}/{cond}/ep{i:03d}"}
            if len(close):
                row |= {"grasp_y": 100 * float(e["eef"][close[0]][1]),
                        "miss": abs(100 * float(e["eef"][close[0]][1]) - 100 * rec["after"][1])}
            rows.append(row)
    return mark_blocked(rows)


def mark_blocked(rows):
    """AMENDED 2026-12-01, after the run (19463) and before the primary was computed: a cell is blocked when its
    settled object misses the same scene's settled d = 0 position plus the commanded offset by > XY_TOL in xy, or its
    settled height differs from d = 0's by > Z_TOL (cm). The frozen rule used move = after - before, but the closed
    loop shifts the object straight after reset, so 'before' is the unsettled pose (z 0.97 vs 0.90 settled) and every
    cell, d = 0 included, was flagged (150 / 150). Scenes without a d = 0 cell are blocked (paired() drops them)."""
    ref = {(r["task"], r["init"]): r["after"] for r in rows if r["d"] == 0}
    for r in rows:
        b = ref.get((r["task"], r["init"]))
        r["blocked"] = b is None or bool(np.abs(r["after"][:2] - b[:2] - r["offset"][:2]).max() > XY_TOL
                                          or abs(r["after"][2] - b[2]) > Z_TOL)
    return rows


def slope(pairs):
    dg, do = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    return float((dg * do).sum() / (do ** 2).sum())


def paired(rows, value):
    """Per scene: [(value(d) - value(0), obj_y(d) - obj_y(0))] for kept d != 0 cells; scenes without a kept d = 0
    are dropped. ``value`` maps a row to a number or None (excluded)."""
    by = {}
    for r in rows:
        by.setdefault((r["task"], r["init"]), {})[r["d"]] = r
    out = {}
    for scene, cells in by.items():
        base = cells.get(0.0)
        if base is None or base["blocked"] or value(base) is None:
            continue
        out[scene] = [(value(c) - value(base), c["obj_y"] - base["obj_y"], d) for d, c in cells.items()
                      if d != 0 and not c["blocked"] and value(c) is not None]
    return out


def boot_slope(per_scene, nb, keep):
    scenes = sorted(s for s in per_scene if any(keep(p[2]) for p in per_scene[s]))
    pick = lambda ss: [p[:2] for s in ss for p in per_scene[s] if keep(p[2])]   # noqa: E731
    est = slope(pick(scenes))
    rng = np.random.default_rng(0)
    tasks = sorted({s[0] for s in scenes})
    strata = [[s for s in scenes if s[0] == t] for t in tasks]
    bs = [slope(pick([st[i] for st in strata for i in rng.integers(0, len(st), len(st))])) for _ in range(nb)]
    return {"est": est, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "scenes": len(scenes), "cells": len(pick(scenes))}


def call(ci):
    lo, hi = ci
    if lo >= 0.7:
        return "ADAPTS"
    if hi <= 0.3:
        return "MEMORIZED"
    return "PARTIAL" if lo > 0 and hi < 1 else "INCONCLUSIVE"


def imagination(root, rows, nb):
    """S3 / S4 at t = 0 chunks: y displacement at the last offset (cm)."""
    with np.load(root / "readouts.npz") as z:
        R = {k: z[k] for k in ("ep", "t", "act", "img", "real", "nearest", "task_mean", "episodes")}
    by_id = {r["id"]: r for r in rows}
    out = {}
    for name in ("act", "img", "real", "nearest", "task_mean"):
        vals = {}
        for c in np.flatnonzero(R["t"] == 0):
            r = by_id[str(R["episodes"][R["ep"][c]])]
            vals[r["id"]] = 100 * float(R[name][c, -1, 1])
        out[name] = vals
    res = {}
    for name in ("act", "img", "real"):
        res[f"b_{name}"] = boot_slope(paired(rows, lambda r, n=name: out[n].get(r["id"])), nb, ALL)
    gap = abs(res["b_real"]["est"] - res["b_act"]["est"])
    res["probe_gate"] = {"abs_b_real_minus_b_act": gap, "passed": bool(gap <= 0.2)}
    if res["probe_gate"]["passed"]:
        diff = paired(rows, lambda r: None if r["id"] not in out["img"] else out["img"][r["id"]] - out["act"][r["id"]])
        res["b_img_minus_b_act"] = boot_slope(diff, nb, ALL)
    err = {}
    for name in ("img", "nearest", "task_mean"):
        for mag in (0.0, 3.0, 6.0):
            e = [abs(out[name][r["id"]] - out["act"][r["id"]]) for r in rows
                 if abs(r["d"]) == mag and not r["blocked"] and r["id"] in out[name] and np.isfinite(out[name][r["id"]])]
            err[f"{name}|d|={mag:g}"] = {"mean_cm": float(np.mean(e)) if e else None, "n": len(e)}
    res["S4_abs_y_error_at_32"] = err
    return res


def analyze(root, nb):
    rows = cells_of(root)
    R = {"episodes": len(rows), "objects": sorted({(r["task"], r["object"]) for r in rows}),
         "blocked": sum(r["blocked"] for r in rows), "no_close": sum("grasp_y" not in r for r in rows)}
    base = [r["success"] for r in rows if r["d"] == 0]
    R["check_d0_success"] = {"rate": float(np.mean(base)), "n": len(base), "passed": bool(np.mean(base) >= 0.8)}
    per = paired(rows, lambda r: r.get("grasp_y"))
    prim = boot_slope(per, nb, ALL)
    ok = R["check_d0_success"]["passed"] and prim["scenes"] >= 20
    R["primary"] = prim | {"call": call(prim["ci95"]) if ok else "INCONCLUSIVE (check failed or < 20 scenes)"}
    R["S2"] = {f"|d|={m}": boot_slope(per, nb, keep=lambda d, m=m: abs(d) == m) for m in (3.0, 6.0)}
    S1 = {}
    for m in (0.0, 3.0, 6.0):
        rs = [r for r in rows if abs(r["d"]) == m and not r["blocked"]]
        k = sum(r["success"] for r in rs)
        fails = [r for r in rs if not r["success"]]
        S1[f"|d|={m:g}"] = {"success": k, "n": len(rs), "ci95": t0.clopper(k, len(rs)) if rs else None,
                            "fail_no_close": sum("miss" not in r for r in fails),
                            "fail_closed_wrong_place": sum(r.get("miss", 0) > MISS for r in fails),
                            "fail_closed_at_object": sum("miss" in r and r["miss"] <= MISS for r in fails),
                            "mean_first_close_miss_cm": float(np.mean([r["miss"] for r in rs if "miss" in r]))
                            if any("miss" in r for r in rs) else None}
    R["S1"] = S1
    R["S3_S4"] = imagination(root, rows, nb)
    return R


def selftest():
    """Planted slopes: grasp follows 0.5 of the object's move -> b 0.5, PARTIAL; 1.0 -> ADAPTS; 0 -> MEMORIZED."""
    rng = np.random.default_rng(1)
    for b, want in ((0.5, "PARTIAL"), (1.0, "ADAPTS"), (0.0, "MEMORIZED")):
        rows = []
        for task in ("t1", "t2", "t3"):
            for init in range(8):
                y0, g0 = rng.normal(0, 2), rng.normal(0, 2)
                for d in (-6.0, -3.0, 0.0, 3.0, 6.0):
                    oy = y0 + d + rng.normal(0, 0.2)
                    rows.append({"task": task, "init": init, "d": d, "obj_y": oy, "blocked": False, "success": True,
                                 "grasp_y": g0 + b * (oy - y0) + rng.normal(0, 0.5)})
        est = boot_slope(paired(rows, lambda r: r.get("grasp_y")), 300, ALL)
        assert abs(est["est"] - b) < 0.05 and call(est["ci95"]) == want, (b, est)
    # exclusions against the settled d = 0 pose (19463: every object drops ~7 cm while settling, d = 0 included)
    cell = lambda d, after: {"task": "t1", "init": 0, "d": d, "after": np.array(after),   # noqa: E731
                             "offset": np.array([0.0, d, 0.0])}
    rows = mark_blocked([cell(0.0, [-9.4, -0.2, 89.8]), cell(6.0, [-9.4, 5.9, 89.9]),     # moved as commanded: kept
                         cell(3.0, [-9.4, -0.1, 89.8]),                                   # stuck at the old spot
                         cell(-3.0, [-9.4, -3.2, 86.5]),                                  # tipped (3.3 cm lower)
                         {**cell(6.0, [0, 6, 90]), "init": 1}])                           # scene without d = 0
    assert [r["blocked"] for r in rows] == [False, False, True, True, True], [r["blocked"] for r in rows]
    print("selftest ok")


def main():
    if Path(sys.argv[1]).name == "selftest":
        return selftest()
    out, nb, root = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(root, nb)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
