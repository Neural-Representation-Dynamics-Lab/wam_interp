"""OBJC1 (pre-registered 2026-11-26, before any object readout was computed): goal correspondence at the object level
(Roadmap E6; mentor D19). Does the imagined future predict where the manipulated OBJECT goes, beyond what the present
already says, the way it predicts the arm (C1)?

    python objc1.py <out json> <n_boot> <n_perm> <replay dir> <run dir> [<run dir> ...]     (replan_cpu.sbatch, 64 GB)

Runs: R1 / B / C / C2 (traj-16209, traj-b-16317, traj-c-16318, traj-c2-17317), native closed loop, LIBERO-Goal.
Labels: exact replay of each recorded episode (replay_objects.py, REPLAY-OBJ 17895): every free object's position.
Manipulated object = the first object the gripper grasps (robosuite _check_grasp); episodes with no grasp excluded.
OBJECT PROBE: centered ridge (traj.cross_fit, same episode folds and lambda grid as the arm probe) from the REAL last
future latent frame to the object's displacement over the last frame's video steps, fitted on every recorded step
of other folds, applied unchanged to the IMAGINED last latent frame of each chunk. Readout = displacement at +32.
PRESENT-ONLY: c1po.present_features (current latent + EEF + gripper + task + step) plus the object's position at t
(z-scored x 50), ridge-fitted on the chunks' actual object displacement at +32.

VALIDITY (per run): present-only error <= task-mean error (cm). GATE (per run): real-future readout's partial corr
      with the actual departure given the present-only departure has lower CI > 0.1, else unanswerable.
PRIMARY (per run): partial corr of the imagined object departure (ABSOLUTE object position at +32 minus the
      other-fold task x step mean, as C1; amended 2026-11-27 before any run from displacement departures)
      with the actual one, given the present-only departure (c1po.partial); episode bootstrap stratified by task.
      PRESENT in >= 3 of the runs that pass (at least 3 must) if lower CI > 0.1; ABSENT in >= 3 if upper CI < 0.1;
      else INCONCLUSIVE.
SECONDARY (descriptive): the same with the imagined ARM departure added to the controls (object beyond the arm);
      chunks where the object moves > 2 cm vs not; cm error of img / present / nearest state / task mean;
      object-gripper distance at +32, imagined vs actual (departure corr); lift within the chunk (z rise > 2 cm):
      AUC of the imagined z displacement vs the present-only one; partner null for the primary.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

import goal_corr as G
import wam_interp.experiments.traj as T

spec = importlib.util.spec_from_file_location("c1po", Path(__file__).with_name("c1po.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

MOVE, LIFT = 0.02, 0.02   # m


def manipulated(rep):
    """Index of the first object grasped, or None."""
    hit = np.argwhere(rep["grasp"])
    return None if not len(hit) else int(hit[np.argmin(hit[:, 0]), 1])


def object_probe(eps, reps, res, keep):
    """Imagined and real-readout object displacement at +32 for res rows in ``keep`` [M_keep, 3]; probe R^2."""
    s, n = int(eps[0]["stride"]), int(eps[0]["vframes"])
    offs = s * np.arange(1, n)
    n_lat = eps[0]["real"][0].shape[1]
    per = (n - 1) // (n_lat - 1)
    cols = slice((n_lat - 2) * per, (n_lat - 1) * per)                  # video steps of the last latent frame
    lat, y, w_ep, base = [], [], [], {}
    for i, (e, rep) in enumerate(zip(eps, reps)):
        if rep["k"] is None:
            continue
        obj = rep["obj"][:, rep["k"]].astype(np.float64)                 # [T+1, 3]
        base[i] = len(lat)
        for j in range(len(e["real"])):
            t = j * s
            lat.append(e["real"][j][:, -1].astype(np.float32).ravel())
            y.append((obj[t + offs[cols]] - obj[t]).ravel())
    lat, y, w_ep = np.stack(lat), np.stack(y), np.array([i for i in base for _ in range(len(eps[i]["real"]))])
    w_fold = w_ep % 5
    rows = np.flatnonzero(keep)
    img = np.stack([eps[res["ep"][c]]["x0"][int(np.flatnonzero(eps[res["ep"][c]]["t"] == res["t"][c])[0])][:, -1]
                    .astype(np.float32).ravel() for c in rows])
    lams = [lam * lat.shape[1] for lam in G.LAMS]
    _, fit, out = T.cross_fit(lat, y, w_fold, {"img": (img, res["fold"][rows])}, lams)
    r2 = float(1 - ((fit - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    crow = np.array([base[res["ep"][c]] + res["t"][c] // s for c in rows])
    return out["img"][:, -3:], fit[crow, -3:], r2


def run_stats(eps, reps, nb, n_perm):
    res = T.analyze(eps, n_folds=5, lams_rel=G.LAMS)
    keep = np.array([reps[i]["k"] is not None for i in res["ep"]])
    s = int(eps[0]["stride"])
    h = int(res["offs"][-1])
    obj_t = np.stack([reps[i]["obj"][t, reps[i]["k"]] for i, t in zip(res["ep"][keep], res["t"][keep])]).astype(np.float64)
    obj_h = np.stack([reps[i]["obj"][t + h, reps[i]["k"]] for i, t in zip(res["ep"][keep], res["t"][keep])]).astype(np.float64)
    act = obj_h - obj_t
    img, real, r2 = object_probe(eps, reps, res, keep)
    sub = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in res.items()}
    task, t, fold, ep = sub["task"], sub["t"], sub["fold"], sub["ep"]
    tm = T.task_mean(act, task, t, fold)                                  # displacement mean: cm-error baseline only
    base = T.task_mean(obj_h, task, t, fold)                              # absolute position at +32 (as C1)
    x = np.concatenate([P.present_features(eps, sub), 50.0 * (obj_t - obj_t.mean(0)) / np.where(obj_t.std(0) > 0, obj_t.std(0), 1.0)], 1)
    _, pres, _ = T.cross_fit(x.astype(np.float32), act, fold, {}, [lam * x.shape[1] for lam in G.LAMS])
    state = np.concatenate([sub["s_eef"], obj_t], 1)
    near = np.full(act.shape, np.nan)
    for i in range(len(act)):
        same = np.flatnonzero((task == task[i]) & (t == t[i]) & (fold != fold[i]))
        if len(same):
            near[i] = act[same[np.argmin(np.linalg.norm(state[same] - state[i], axis=1))]]
    d = {"act": obj_h - base, "img": obj_t + img - base, "real": obj_t + real - base, "present": obj_t + pres - base}
    arm_abs = sub["s_eef"] + sub["act"][:, -1]
    arm = sub["s_eef"] + sub["img"][:, -1] - T.task_mean(arm_abs, task, t, fold)   # imagined arm departure (control)
    reps_b = list(G.boot_rows(ep, task, nb))

    def stat(fn):
        return G.ci(float(fn(np.arange(len(ep)))), [fn(i) for i in reps_b])

    out = {"chunks": int(len(ep)), "episodes": int(len(np.unique(ep))), "excluded_episodes_no_grasp":
           int(sum(r["k"] is None for r in reps)), "probe_r2_last_frame": r2,
           "error_cm": {k: float(np.nanmean(100 * np.linalg.norm(p - act, axis=1)))
                        for k, p in {"img": img, "present": pres, "task_mean": tm, "nearest": near, "real": real}.items()},
           "partial": {k: stat(lambda i, k=k: P.partial(d["act"][i], d[k][i], d["present"][i])) for k in ("img", "real")},
           "partial_beyond_arm": stat(lambda i: P.partial(d["act"][i], d["img"][i], np.concatenate([d["present"][i], arm[i]], 1)))}
    moving = np.linalg.norm(act, axis=1) > MOVE
    out["by_motion"] = {name: {"chunks": int(m.sum()), "partial_img": float(P.partial(d["act"][m], d["img"][m], d["present"][m]))
                               if m.sum() > 10 else None} for name, m in (("moving", moving), ("static", ~moving))}
    eef_h = sub["s_eef"] + sub["act"][:, -1]
    dist_act = np.linalg.norm(eef_h - obj_h, axis=1)
    dist_img = np.linalg.norm((sub["s_eef"] + sub["img"][:, -1]) - (obj_t + img), axis=1)
    dtm = T.task_mean(dist_act[:, None], task, t, fold)[:, 0]
    out["obj_gripper_distance_dep_corr"] = stat(lambda i: T._corr(dist_act[i] - dtm[i], dist_img[i] - dtm[i]))
    lift = act[:, 2] > LIFT
    if 5 <= lift.sum() <= len(lift) - 5:
        out["lift_auc"] = {"img": G.auc(img[:, 2], lift), "present": G.auc(pres[:, 2], lift), "positives": int(lift.sum())}
    rng = np.random.default_rng(0)
    null = []
    for _ in range(n_perm):
        q = T.partners(task, t, rng)
        k = q >= 0
        null.append(P.partial(d["act"][k], d["img"][q[k]], d["present"][k]))
    out["partial_null"] = [float(np.mean(null)), *np.quantile(null, [0.025, 0.975]).tolist()]
    out["valid"] = bool(out["error_cm"]["present"] <= out["error_cm"]["task_mean"])
    out["gate"] = bool(out["partial"]["real"]["ci95"][0] > P.SESOI)
    return out


def selftest():
    rep = {"grasp": np.zeros((10, 3), bool)}
    assert manipulated(rep) is None
    rep["grasp"][6, 2] = rep["grasp"][4, 1] = True
    assert manipulated(rep) == 1
    P.selftest()                                   # the partial-corr statistics and the call rule
    runs = {k: {"valid": True, "gate": True, "partial": {"img": {"ci95": [lo, lo + 0.1]}}} for k, lo in
            zip("abcd", (-0.05, -0.02, -0.01, 0.2))}
    assert P.call(runs).startswith("ABSENT"), P.call(runs)
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, n_perm = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rep_dir, runs = Path(sys.argv[4]), [Path(p) for p in sys.argv[5:]]
    R = {}
    for run in runs:
        eps = T.load_episodes(run)
        reps = []
        for e in eps:
            with np.load(rep_dir / run.name / f"{e['id']}.npz") as z:
                rep = {k: z[k] for k in ("obj", "grasp", "names")}
            if len(rep["obj"]) != len(e["eef"]):
                raise ValueError(f"{run.name}/{e['id']}: replay {len(rep['obj'])} steps vs recording {len(e['eef'])}")
            rep["k"] = manipulated(rep)
            reps.append(rep)
        R[run.name] = run_stats(eps, reps, nb, n_perm)
        print(run.name, json.dumps({k: R[run.name][k] for k in ("valid", "gate", "error_cm", "partial", "probe_r2_last_frame")}),
              flush=True)
        out.write_text(json.dumps(R, indent=2))
    R["call"] = P.call({k: v for k, v in R.items()})
    print("CALL", R["call"], flush=True)
    out.write_text(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
