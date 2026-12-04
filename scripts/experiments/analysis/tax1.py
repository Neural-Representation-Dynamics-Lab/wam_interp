"""TAX1 (pre-registered 2026-11-26, frozen before OODL1's output is opened): the mentor's failure taxonomy (D17) on an
out-of-distribution layout. When the task's object is moved sideways (OODL1), do failures start in the imagination
(it imagines the grasp at the usual spot and the robot follows) or after it (it imagines the moved object, and the
action still fails)?

    python tax1.py <out json> <n_boot> <n_perm> <OODL1 compact run dir>       (selftest: <out json> named "selftest")

Data: OODL1 (oodl1.py's cells, exclusions and d = 0 pairing; readouts.npz probe readouts per chunk).
Per episode with an executed close at step tc, the IMAGINED grasp point is the chunk with the largest replan step
t <= tc - 24, read at the offset nearest tc - t: y = s_eef_y(t) + img_y(t, offset). The same chunk gives the REAL
readout (known answer) and the PRESENT EEF y at t (no-imagination control). Each is paired to the scene's d = 0
episode: label + if (value(d) - value(0)) / (obj_y(d) - obj_y(0)) > 0.5. A cell is OOD if d != 0.
Labels per OOD cell: F (imagination moved with the object), A (executed grasp moved: grasp_y), P (present), K (real).

GATES: d = 0 success >= 0.8; known answer K agrees with A in >= 0.8 of OOD cells; >= 10 OOD cells in each F class;
       >= 10 OOD failures. If any fails: the 2 x 2 counts are reported, no call.
PRIMARY: delta = success(F+) - success(F-) over OOD cells; 95% bootstrap over scenes stratified by task.
       PRESENT (failures start in the imagination) if lower > 0 and delta >= 0.2; ABSENT if the CI lies within
       [-0.15, 0.15]; else INCONCLUSIVE.
SECONDARY (descriptive): the 2 x 2 counts F x success and F x A, with success in each cell; delta for the present
       label P and the paired delta_F - delta_P (does the imagination say more than where the arm already is); delta
       per |d| (3, 6); delta with the label from the t = 0 imagination at +32 (upstream label); permutation null for
       delta (F shuffled within task x |d|); d = 0 (ID) success and failure counts.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

import goal_corr as G

spec = importlib.util.spec_from_file_location("oodl1", Path(__file__).with_name("oodl1.py"))
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)

LEAD = 24        # steps: the imagination is read at least this long before the executed close
RATIO = 0.5      # label + if the value moved at least half as far as the object
LABELS = ("F", "A", "P", "K", "T0")


def values(root, rows):
    """Adds img_y / real_y / pres_y (cm, at the chunk before the close) and t0_y (t = 0 imagination at +32) to rows."""
    with np.load(root / "readouts.npz") as z:
        R = {k: z[k] for k in ("ep", "t", "img", "real", "s_eef", "offs", "episodes")}
    chunk_id = R["episodes"][R["ep"]]
    with np.load(root / "episodes.npz") as z:
        data = {k.rsplit("__", 1)[0]: None for k in z.files}
        data = {e: {f: z[f"{e}__{f}"] for f in ("eef", "grip", "t", "cmd")} for e in data}
    for r in rows:
        mine = np.flatnonzero(chunk_id == r["id"])
        t0 = mine[R["t"][mine] == 0]
        if len(t0):
            r["t0_y"] = 100 * float(R["s_eef"][t0[0], 1] + R["img"][t0[0], -1, 1])
        close, _ = G.events(G.executed_gripper(data[r["id"].replace("/", "__")]))
        if not len(close):
            continue
        before = mine[R["t"][mine] <= close[0] - LEAD]
        if not len(before):
            continue
        c = before[np.argmax(R["t"][before])]
        j = int(np.argmin(np.abs(R["offs"] - (close[0] - R["t"][c]))))
        r["img_y"] = 100 * float(R["s_eef"][c, 1] + R["img"][c, j, 1])
        r["real_y"] = 100 * float(R["s_eef"][c, 1] + R["real"][c, j, 1])
        r["pres_y"] = 100 * float(R["s_eef"][c, 1])
    return rows


def ood_cells(rows):
    """One dict per kept OOD cell with its labels; counts of excluded cells."""
    key = {"F": "img_y", "A": "grasp_y", "P": "pres_y", "K": "real_y", "T0": "t0_y"}
    by = {}
    for r in rows:
        by.setdefault((r["task"], r["init"]), {})[r["d"]] = r
    out, excluded = [], {"no_base": 0, "blocked": 0, "missing_value": 0}
    for scene, cells in by.items():
        base = cells.get(0.0)
        for d, c in cells.items():
            if d == 0:
                continue
            if base is None or base["blocked"] or any(k not in base for k in key.values()):
                excluded["no_base"] += 1
            elif c["blocked"]:
                excluded["blocked"] += 1
            elif any(k not in c for k in key.values()):
                excluded["missing_value"] += 1
            else:
                do = c["obj_y"] - base["obj_y"]
                out.append({"scene": scene, "task": scene[0], "d": d, "success": c["success"]}
                           | {lab: bool((c[k] - base[k]) / do > RATIO) for lab, k in key.items()})
    return out, excluded


def delta(cells, lab):
    a = [c["success"] for c in cells if c[lab]]
    b = [c["success"] for c in cells if not c[lab]]
    return float(np.mean(a) - np.mean(b)) if a and b else float("nan")


def boot(cells, nb, fn):
    scenes = sorted({c["scene"] for c in cells})
    by = {s: [c for c in cells if c["scene"] == s] for s in scenes}
    strata = [[s for s in scenes if s[0] == t] for t in sorted({s[0] for s in scenes})]
    rng = np.random.default_rng(0)
    bs = [fn([c for st in strata for i in rng.integers(0, len(st), len(st)) for c in by[st[i]]]) for _ in range(nb)]
    return {"est": fn(cells), "ci95": np.nanpercentile(bs, [2.5, 97.5]).tolist(), "scenes": len(scenes),
            "cells": len(cells)}


def call(ci, est):
    lo, hi = ci
    if lo > 0 and est >= 0.2:
        return "PRESENT: OOD failures start in the imagination"
    if lo >= -0.15 and hi <= 0.15:
        return "ABSENT: success does not depend on whether the imagination moved with the object"
    return "INCONCLUSIVE"


def table(cells, lab, other):
    return {f"{lab}{'+' if f else '-'}{other}{'+' if o else '-'}": sum(c[lab] == f and c[other] == o for c in cells)
            for f in (True, False) for o in (True, False)}


def analyze(rows, nb, n_perm):
    cells, excluded = ood_cells(rows)
    base = [r["success"] for r in rows if r["d"] == 0]
    R = {"excluded": excluded, "ood_cells": len(cells),
         "id_d0": {"success": int(sum(base)), "failure": int(len(base) - sum(base))}}
    for c in cells:
        c["S"] = c["success"]
    R["F_x_success"] = table(cells, "F", "S")
    R["F_x_A"] = table(cells, "F", "A")
    R["success_in"] = {k: float(np.mean([c["success"] for c in cells if (c["F"], c["A"]) == f]))
                       if any((c["F"], c["A"]) == f for c in cells) else None
                       for k, f in (("F+A+", (True, True)), ("F+A-", (True, False)), ("F-A+", (False, True)),
                                    ("F-A-", (False, False)))}
    agree = float(np.mean([c["K"] == c["A"] for c in cells])) if cells else 0.0
    gates = {"d0_success": bool(np.mean(base) >= 0.8), "known_answer_K_vs_A": agree,
             "known_answer": bool(agree >= 0.8), "F_classes": bool(min(sum(c["F"] for c in cells),
                                                                        sum(not c["F"] for c in cells)) >= 10),
             "ood_failures": bool(sum(not c["success"] for c in cells) >= 10)}
    R["gates"] = gates
    prim = boot(cells, nb, lambda cs: delta(cs, "F"))
    ok = gates["d0_success"] and gates["known_answer"] and gates["F_classes"] and gates["ood_failures"]
    R["primary"] = prim | {"call": call(prim["ci95"], prim["est"]) if ok else "no call (gate failed)"}
    R["present_label"] = boot(cells, nb, lambda cs: delta(cs, "P"))
    R["F_minus_P"] = boot(cells, nb, lambda cs: delta(cs, "F") - delta(cs, "P"))
    R["by_abs_d"] = {f"|d|={m:g}": boot([c for c in cells if abs(c["d"]) == m], nb, lambda cs: delta(cs, "F"))
                     for m in (3.0, 6.0)}
    R["t0_label"] = boot(cells, nb, lambda cs: delta(cs, "T0"))
    rng = np.random.default_rng(1)
    null = []
    for _ in range(n_perm):
        sh = [dict(c) for c in cells]
        for g in {(c["task"], abs(c["d"])) for c in cells}:
            idx = [i for i, c in enumerate(sh) if (c["task"], abs(c["d"])) == g]
            for i, f in zip(idx, rng.permutation([sh[i]["F"] for i in idx])):
                sh[i]["F"] = bool(f)
        null.append(delta(sh, "F"))
    R["perm_null"] = [float(np.nanmean(null)), *np.nanpercentile(null, [2.5, 97.5]).tolist()]
    return R


def selftest():
    """Planted: success depends on the imagined grasp moving (PRESENT); then success independent of it (ABSENT)."""
    rng = np.random.default_rng(2)
    for dep, want in ((True, "PRESENT"), (False, "ABSENT")):
        rows = []
        for task in ("t1", "t2", "t3", "t4"):
            for init in range(30):
                y0 = rng.normal(0, 2)
                for d in (-6.0, -3.0, 0.0, 3.0, 6.0):
                    moved = d == 0 or rng.random() < 0.5
                    f = (y0 + d) if moved else y0
                    ok = rng.random() < ((0.9 if moved else 0.2) if dep else 0.6)
                    rows.append({"task": task, "init": init, "d": d, "obj_y": y0 + d, "blocked": False,
                                 "success": bool(ok if d else True), "grasp_y": f + rng.normal(0, 0.3),
                                 "img_y": f + rng.normal(0, 0.3), "real_y": f + rng.normal(0, 0.3),
                                 "pres_y": y0 + rng.normal(0, 0.3), "t0_y": f + rng.normal(0, 0.3)})
        R = analyze(rows, 300, 50)
        assert R["gates"]["known_answer"] and R["primary"]["call"].startswith(want), (want, R["primary"], R["gates"])
    print("selftest ok", flush=True)


def main():
    if Path(sys.argv[1]).name == "selftest":
        return selftest()
    out, nb, n_perm, root = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    selftest()
    R = analyze(values(root, O.cells_of(root)), nb, n_perm)
    out.write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
