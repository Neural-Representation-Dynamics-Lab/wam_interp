"""BUCKETS1 (pre-registered 2026-11-26, before any of its data exists): the future x action buckets, per property.
For each episode, is the imagined future right about the property, and is the executed action right about it?

    python buckets1.py <out json> <n_boot> <unused> <replay dir> <run dir> [<run dir> ...]     (replan_cpu.sbatch)

Runs: compact --record runs with one condition (readouts.npz, episodes.npz, closed_loop/*/*/libero_*.json), and an
object replay from replay_objects.py that logs the task's objects of interest ("interest"). First use: the LIBERO-90
recorded rerun (natural OOD tasks, row wam_interp-8). Target = the first object of interest with a free joint.
The imagined grasp point is read as in TAX1: the chunk with the largest replan step <= first close - 24, at the
offset nearest the close (arm probe readout). The present label uses the EEF at that chunk.

Properties (per episode with an executed close):
  location  F+ imagined grasp point within 5 cm (xy) of the target at the close; A+ executed EEF at the close within
            5 cm (5 cm, not 3, because the probe errs ~3-4 cm on real frames).
  target    F+ the free object nearest (xy) to the imagined grasp point is the target; A+ the first grasped object
            (replay _check_grasp) is the target.
For each property: delta = P(A+ | F+) - P(A+ | F-); the same with the present label (P) and the real-future readout
(K, known answer); bootstrap over episodes stratified by task. Also the 2 x 2 counts and success within each cell.
GATE per property: K agrees with A in >= 0.8 of episodes, and >= 10 episodes in each F class.
PRIMARY per property (if the gate passes): delta_F - delta_P > 0 with lower CI > 0.1 -> the imagination predicts the
action's correctness beyond the present; upper CI < 0.1 -> NO; else INCONCLUSIVE. Reported per property, no pooling.
"""
import json
import sys
from pathlib import Path

import numpy as np

import goal_corr as G

LEAD, RADIUS, SESOI = 24, 5.0, 0.1   # steps, cm, delta


def episodes(run, rep_dir):
    """One dict per episode with a close: task, success, and the y/x positions needed for both properties (cm)."""
    run = Path(run)
    with np.load(run / "readouts.npz") as z:
        R = {k: z[k] for k in ("ep", "t", "img", "real", "s_eef", "offs", "episodes")}
    cid = R["episodes"][R["ep"]]
    with np.load(run / "episodes.npz") as z:
        ids = sorted({k.rsplit("__", 1)[0] for k in z.files})
        data = {i: {f: z[f"{i}__{f}"] for f in ("eef", "grip", "t", "cmd")} for i in ids}
    success = {}
    for res in sorted(run.glob("closed_loop/*/*/libero_*.json")):
        for k, tr in enumerate(json.loads(res.read_text())["tasks"][0]["trials"]):
            success[f"{res.parent.parent.name}/ep{k:03d}"] = bool(tr["success"])
    out = []
    for key, e in data.items():
        eid = key.replace("__", "/")
        close, _ = G.events(G.executed_gripper(e))
        mine = np.flatnonzero(cid == eid)
        before = mine[R["t"][mine] <= (close[0] - LEAD if len(close) else -1)]
        if not len(close) or not len(before):
            continue
        with np.load(Path(rep_dir) / run.name / f"{eid}.npz") as z:
            rep = {k: z[k] for k in ("obj", "grasp", "names", "interest")}
        names = [str(n) for n in rep["names"]]
        free = [names.index(str(x)) for x in rep["interest"] if str(x) in names]   # in the task's interest order
        if not free:
            continue
        tgt, tc = free[0], int(close[0])
        c = before[np.argmax(R["t"][before])]
        j = int(np.argmin(np.abs(R["offs"] - (tc - R["t"][c]))))
        objs = 100 * rep["obj"][tc, :, :2].astype(np.float64)                 # [K, 2] cm at the close
        hit = np.argwhere(rep["grasp"])
        first = int(hit[np.argmin(hit[:, 0]), 1]) if len(hit) else None
        pts = {"F": 100 * (R["s_eef"][c, :2] + R["img"][c, j, :2]), "K": 100 * (R["s_eef"][c, :2] + R["real"][c, j, :2]),
               "P": 100 * R["s_eef"][c, :2], "A": 100 * e["eef"][tc, :2]}
        row = {"task": eid.split("/")[0], "id": eid, "success": success.get(eid)}
        for lab, p in pts.items():
            row[f"location_{lab}"] = bool(np.linalg.norm(p - objs[tgt]) <= RADIUS)
            if lab != "A":
                row[f"target_{lab}"] = bool(int(np.argmin(np.linalg.norm(objs - p, axis=1))) == tgt)
        row["target_A"] = first == tgt
        out.append(row)
    return out


def delta(rows, prop, lab):
    a = [r[f"{prop}_A"] for r in rows if r[f"{prop}_{lab}"]]
    b = [r[f"{prop}_A"] for r in rows if not r[f"{prop}_{lab}"]]
    return float(np.mean(a) - np.mean(b)) if a and b else float("nan")


def boot(rows, nb, fn):
    tasks = sorted({r["task"] for r in rows})
    strata = [[r for r in rows if r["task"] == t] for t in tasks]
    rng = np.random.default_rng(0)
    bs = [fn([st[i] for st in strata for i in rng.integers(0, len(st), len(st))]) for _ in range(nb)]
    return {"est": fn(rows), "ci95": np.nanpercentile(bs, [2.5, 97.5]).tolist(), "episodes": len(rows)}


def analyze(rows, nb):
    R = {"episodes": len(rows)}
    for prop in ("location", "target"):
        agree = float(np.mean([r[f"{prop}_K"] == r[f"{prop}_A"] for r in rows])) if rows else 0.0
        n_f = sum(r[f"{prop}_F"] for r in rows)
        gate = bool(agree >= 0.8 and min(n_f, len(rows) - n_f) >= 10)
        res = {"known_answer_agreement": agree, "F_plus": int(n_f), "gate": gate,
               "counts": {f"F{'+' if f else '-'}A{'+' if a else '-'}": sum(r[f"{prop}_F"] == f and r[f"{prop}_A"] == a
                                                                          for r in rows)
                          for f in (True, False) for a in (True, False)},
               "delta_F": boot(rows, nb, lambda rs, p=prop: delta(rs, p, "F")),
               "delta_P": boot(rows, nb, lambda rs, p=prop: delta(rs, p, "P")),
               "delta_F_minus_P": boot(rows, nb, lambda rs, p=prop: delta(rs, p, "F") - delta(rs, p, "P"))}
        lo, hi = res["delta_F_minus_P"]["ci95"]
        res["call"] = ("no call (gate failed)" if not gate else "YES: beyond the present" if lo > SESOI
                       else "NO" if hi < SESOI else "INCONCLUSIVE")
        known = [r for r in rows if r["success"] is not None]
        res["success_by_cell"] = {c: float(np.mean([r["success"] for r in known if (r[f"{prop}_F"], r[f"{prop}_A"]) == k]))
                                  if any((r[f"{prop}_F"], r[f"{prop}_A"]) == k for r in known) else None
                                  for c, k in (("F+A+", (True, True)), ("F+A-", (True, False)),
                                               ("F-A+", (False, True)), ("F-A-", (False, False)))}
        R[prop] = res
    return R


def selftest():
    rng = np.random.default_rng(6)
    rows = []
    for t in range(8):
        for k in range(40):
            f = bool(rng.random() < 0.5)
            a = bool(rng.random() < (0.9 if f else 0.2))          # the action is right when the imagination is
            p = bool(rng.random() < 0.5)                           # the present says nothing about it
            rows.append({"task": f"t{t}", "id": f"t{t}/ep{k:03d}", "success": a,
                         "location_F": f, "location_K": a, "location_P": p, "location_A": a,
                         "target_F": p, "target_K": a, "target_P": p, "target_A": a})
    R = analyze(rows, 300)
    assert R["location"]["call"].startswith("YES"), R["location"]
    assert R["target"]["call"] in ("NO", "INCONCLUSIVE"), R["target"]                # F = P: no gain over the present
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, rep_dir, runs = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), [Path(p) for p in sys.argv[5:]]
    R = {run.name: analyze(episodes(run, rep_dir), nb) for run in runs}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
