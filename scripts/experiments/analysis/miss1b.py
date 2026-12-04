"""MISS1b (pre-registered 2026-11-25 before any replay label was read; a new test, not a rescue of MISS1, whose
finger-width label turned out to track object size): does the imagined future foresee whether an executed grasp
HOLDS the object or closes on AIR? Labels from an exact simulator replay with object logging (replay_objects.py).
Saved runs: ID (R1, B, C, C2 pooled) and camera-noise OOD (D), separately.

    python miss1b.py <out json> <n_boot> <unused> <replay dir> <run dir> [<run dir> ...]   (the run with cx0 is OOD)

Event: each executed close command (goal_corr.events on the executed gripper). Its object: the movable object
nearest the EEF at the close; closes farther than NEAR = 8 cm from every movable object (drawer handles, stove knob)
are excluded and counted. HOLD = robosuite _check_grasp (both fingers touch that object) at SETTLE = 12 steps after
the close; AIR otherwise. Descriptive agreement: the object rises >= 2 cm within 40 steps of the close.
GATE M0: >= 20 AIR and >= 20 HOLD events per condition. Forecast rows, scores, GATE M1 and the PRIMARY exactly as
MISS1 (latent_events.cross_scores / evaluate: ridge cross-fitted by episode on REAL future latents, applied to the
imagined x0; current = current-frame latent + task + step; M1: AUC(real) - AUC(current) CI > 0; PRIMARY:
AUC(img) - AUC(current) CI > 0 -> the imagination foresees hold vs air, < 0 -> worse than the present, else
inconclusive). Rows: chunks at t whose window (t, t + 32] holds a labelled close; label = the first such close.
Descriptive: imagined-says-hold (score > 0.5) x actual 2 x 2; air rate per condition.
"""
import json
import sys
from pathlib import Path

import numpy as np
from einops import rearrange

import goal_corr as G
import latent_events as L
import wam_interp.experiments.traj as T

SETTLE, H, NEAR, LIFT, LIFT_WIN = 12, 32, 0.08, 0.02, 40


def closes(e, rep):
    """[(close step, hold or None if excluded, lifted)] for one episode."""
    close, _ = G.events(G.executed_gripper(e))
    out = []
    for c in close:
        if c + SETTLE >= len(rep["grasp"]):
            continue
        d = np.linalg.norm(rep["obj"][c] - e["eef"][c][None], axis=1)
        k = int(np.argmin(d))
        if d[k] > NEAR:
            out.append((int(c), None, None))
            continue
        z = rep["obj"][c:c + LIFT_WIN + 1, k, 2]
        out.append((int(c), bool(rep["grasp"][c + SETTLE, k]), bool(z.max() - z[0] >= LIFT)))
    return out


def rows_of(eps, reps, tasks, offset):
    rows = []
    for i, e in enumerate(eps):
        s, ev = int(e["stride"]), [x for x in closes(e, reps[i]) if x[1] is not None]
        for r, t in enumerate(e["t"]):
            t = int(t)
            hit = [h for c, h, _ in ev if t < c <= t + H]
            if not hit or t // s >= len(e["real"]):
                continue
            real = e["real"][t // s].astype(np.float32)
            rows.append({"ep": offset + i, "task": tasks.index(e["task"]), "t": t, "hold": hit[0],
                         "real": rearrange(real[:, 1:], "c f h w -> (c f h w)"),
                         "img": rearrange(e["x0"][r].astype(np.float32), "c f h w -> (c f h w)"),
                         "cur": rearrange(real[:, 0], "c h w -> (c h w)")})
    return rows


def main():
    out, nb, rep_dir, runs = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), [Path(p) for p in sys.argv[5:]]
    data = {run: T.load_episodes(run) for run in runs}
    reps = {}
    for run, eps in data.items():
        reps[run] = []
        for e in eps:
            with np.load(rep_dir / run.name / f"{e['id']}.npz") as z:
                rep = {k: z[k] for k in ("obj", "grasp")}
            if len(rep["obj"]) != len(e["eef"]):
                raise ValueError(f"{run.name}/{e['id']}: replay {len(rep['obj'])} steps vs recording {len(e['eef'])}")
            reps[run].append(rep)
    tasks = sorted({e["task"] for eps in data.values() for e in eps})
    groups = {"ID": [r for r in runs if not any("cx0" in e for e in data[r])],
              "OOD_camera_noise": [r for r in runs if any("cx0" in e for e in data[r])]}
    R = {}
    for cond, rs in groups.items():
        rows, offset, ev = [], 0, []
        for run in rs:
            rows += rows_of(data[run], reps[run], tasks, offset)
            offset += len(data[run])
            ev += [x for e, rep in zip(data[run], reps[run]) for x in closes(e, rep)]
        lab = [x for x in ev if x[1] is not None]
        n_hold, n_air = sum(x[1] for x in lab), sum(not x[1] for x in lab)
        agree = float(np.mean([x[1] == x[2] for x in lab])) if lab else None
        m0 = n_air >= 20 and n_hold >= 20
        res = {"events": {"hold": n_hold, "air": n_air, "excluded_far": len(ev) - len(lab)},
               "air_rate": n_air / len(lab) if lab else None, "hold_vs_lift_agreement": agree,
               "chunks": len(rows), "gate_M0": bool(m0)}
        if m0 and len({r["hold"] for r in rows}) == 2:
            sc, y, ep = L.cross_scores(rows, len(tasks), "hold")
            ev_res = L.evaluate(sc, y, ep, np.array([r["task"] for r in rows]), nb)
            pred = sc["img"] > 0.5
            res |= {"gate_M1": ev_res["gate_passed"], "auc": ev_res["auc"], "diff": ev_res["diff"],
                    "call": ev_res["call"] if ev_res["gate_passed"] else "unanswerable (gate M1 failed)",
                    "event_2x2": {"img_hold_actual_hold": int((pred & y).sum()), "img_hold_actual_air": int((pred & ~y).sum()),
                                  "img_air_actual_hold": int((~pred & y).sum()), "img_air_actual_air": int((~pred & ~y).sum())}}
        else:
            res["call"] = "unanswerable (gate M0 failed)"
        R[cond] = res
        print(cond, json.dumps(res), flush=True)
    out.write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
