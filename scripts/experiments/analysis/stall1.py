"""STALL1 (pre-registered 2026-12-02, before any img / real / ko value of these runs was looked at): in natural
failures on untrained LIBERO-90 tasks the arm ends in a long stall (65 / 67 failures of l90-rec-19563, read from the
executed EEF only). Is the stall in the imagination (the imagined arm is still too), or does every replan imagine the
arm moving along its own plan while the executed arm stays put?

    python stall1.py <out json> <n_boot> <unused> <run dir> [<run dir> ...]      (compact --record runs, replan 8)

Chunks (one per replan; displacements at +h steps from the present EEF, metres; commands in controller units):
  stall chunk       executed |act[+32]| < 2 cm
  persisting stall  in a failed episode, the final run of consecutive stall chunks that reaches the episode's last
                    chunk with a full +32 future, if the run has >= 3 chunks
  moving chunk      executed |act[+32]| >= 2 cm (any episode)
u = unit direction of the chunk's own commanded 32-step displacement cmd[+32] (chunks with |cmd[+32]| < 1e-6 dropped).
PRIMARY (first run given): D = mean over persisting-stall chunks of 100 * (img[+32] - real[+32]) . u  (cm), i.e. how
far the imagined arm moves along its own plan beyond what the probe reads on the real future frames. Isotropic
readout noise projects to 0 on u, so noisier imagined latents alone give D ~ 0. 95% bootstrap over episodes,
stratified by task. SESOI 1 cm.
  PROMISES MOTION  lower CI > 1 cm   (the stall is downstream of the imagination: execution / replanning)
  STILL            CI inside [-1, 1] (the stall starts in the imagination)
  else INCONCLUSIVE
GATE (else no call): on moving chunks corr(real[+32] . u, act[+32] . u) >= 0.5 (the probe reads motion along the
plan), and >= 10 episodes with a persisting stall.
DESCRIPTIVE (no call): D on moving chunks; along-u displacement at +8 / +16 / +32 for img, real, act (cm) and cmd
(units) in stalls vs moving chunks; probe-free |ko[+32]| - |cmd[+32]| and |alt[+32]| - |cmd[+32]| (units: does hiding
the future, or a new seed, change the stalled plan's size); the same for every further run given (replication).
"""
import json
import sys
from pathlib import Path

import numpy as np

import goal_corr as G

STALL_CM, MIN_RUN, SESOI = 2.0, 3, 1.0


def load(run):
    run = Path(run)
    with np.load(run / "readouts.npz") as z:
        R = {k: z[k] for k in ("ep", "t", "task", "offs", "episodes", "act", "img", "real", "cmd", "ko", "alt")}
    R["id"] = R["episodes"][R["ep"]]
    success = {}
    for res in sorted(run.glob("closed_loop/*/*/libero_*.json")):
        for k, tr in enumerate(json.loads(res.read_text())["tasks"][0]["trials"]):
            success[f"{res.parent.parent.name}/ep{k:03d}"] = bool(tr["success"])
    R["success"] = np.array([success[str(i).replace("__", "/")] for i in R["id"]])
    return R


def label(R):
    """'stall' (persisting), 'move' or '' per chunk."""
    j = int(np.flatnonzero(R["offs"] == 32)[0])
    m32 = 100 * np.linalg.norm(R["act"][:, j], axis=-1)
    lab = np.where(m32 >= STALL_CM, "move", "").astype(object)
    for e in np.unique(R["id"]):
        rows = np.flatnonzero(R["id"] == e)
        if R["success"][rows[0]]:
            continue
        rows = rows[np.argsort(R["t"][rows])]
        run = 0
        for r in rows[::-1]:
            if m32[r] >= STALL_CM:
                break
            run += 1
        if run >= MIN_RUN:
            lab[rows[len(rows) - run:]] = "stall"
    return lab


def along(R):
    """Along-u displacements per chunk: dict name -> [M, H] (cm for img / real / act, units for cmd)."""
    j = int(np.flatnonzero(R["offs"] == 32)[0])
    c = R["cmd"][:, j]
    n = np.linalg.norm(c, axis=-1)
    u = c / np.where(n > 1e-6, n, np.nan)[:, None]
    out = {k: 100 * np.einsum("mhd,md->mh", R[k], u) for k in ("img", "real", "act")}
    out["cmd"] = np.einsum("mhd,md->mh", R["cmd"], u)
    return out, j


def mean_ci(x, rows_ok, R, nb, seed=0):
    """Mean of x over rows_ok, 95% bootstrap over episodes stratified by task."""
    idx = np.flatnonzero(rows_ok & np.isfinite(x))
    if not len(idx):
        return {"est": float("nan"), "ci95": [float("nan")] * 2, "chunks": 0, "episodes": 0}
    ep, task = R["id"][idx], R["task"][idx]
    reps = [np.mean(x[idx][b]) for b in G.boot_rows(ep, task, nb, seed)]
    out = G.ci(float(np.mean(x[idx])), reps)
    return out | {"chunks": int(len(idx)), "episodes": int(len(np.unique(ep)))}


def analyze(R, nb):
    lab = label(R)
    a, j = along(R)
    st, mv = lab == "stall", lab == "move"
    D = a["img"][:, j] - a["real"][:, j]
    ok = mv & np.isfinite(a["real"][:, j]) & np.isfinite(a["act"][:, j])
    gate_corr = float(np.corrcoef(a["real"][ok, j], a["act"][ok, j])[0, 1])
    n_ep = int(len(np.unique(R["id"][st])))
    prim = mean_ci(D, st, R, nb)
    lo, hi = prim["ci95"]
    gate = gate_corr >= 0.5 and n_ep >= 10
    call = ("no call (gate failed)" if not gate else "PROMISES MOTION" if lo > SESOI else
            "STILL" if -SESOI <= lo and hi <= SESOI else "INCONCLUSIVE")
    hs = {int(h): i for i, h in enumerate(R["offs"]) if int(h) in (8, 16, 32)}
    desc = {g: {f"{k}@{h}": mean_ci(a[k][:, i], m, R, nb)["est"] for k in a for h, i in hs.items()}
            for g, m in (("stall", st), ("move", mv))}
    size = {f"{k}_minus_cmd": {g: mean_ci(np.linalg.norm(R[k][:, j], axis=-1) - np.linalg.norm(R["cmd"][:, j], axis=-1),
                                          m, R, nb) for g, m in (("stall", st), ("move", mv))} for k in ("ko", "alt")}
    return {"chunks": int(len(lab)), "stall_chunks": int(st.sum()), "move_chunks": int(mv.sum()),
            "stall_episodes": n_ep, "failed_episodes": int(len(np.unique(R["id"][~R["success"]]))),
            "gate": {"corr_real_act_moving": gate_corr, "stall_episodes": n_ep, "passed": bool(gate)},
            "primary_D_cm": prim, "call": call, "D_moving_cm": mean_ci(D, mv, R, nb),
            "along_u": desc, "probe_free_units": size}


def selftest():
    """Known answers: imagined motion along u -> PROMISES; isotropic imagined noise -> STILL; real motion -> moving."""
    rng = np.random.default_rng(0)
    offs = np.arange(4, 33, 4)

    def fake(kind):
        n_ep, n_ch = 30, 20
        ep, t, task = np.repeat(np.arange(n_ep), n_ch), np.tile(np.arange(n_ch) * 8, n_ep), np.repeat(np.arange(n_ep) % 6, n_ch)
        M = len(ep)
        u = rng.normal(size=(M, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        ramp = (offs / 32.0)[None, :, None]
        move = (np.tile(np.arange(n_ch), n_ep) < 8)[:, None, None]            # first 8 chunks move 6 cm, then stall
        size = rng.uniform(0.03, 0.09, size=(M, 1, 1))                         # 3-9 cm moves
        act = move * size * ramp * u[:, None] + 0.001 * rng.normal(size=(M, 8, 3))
        real = act + 0.01 * rng.normal(size=(M, 8, 3))
        img = real + (0.03 * ramp * u[:, None] if kind == "promise" else 0.03 * rng.normal(size=(M, 8, 3)))
        cmd = 4.0 * ramp * u[:, None]
        R = {"ep": ep, "t": t, "task": task, "offs": offs, "episodes": np.array([f"t{q % 6}__ep{q:03d}" for q in range(n_ep)]),
             "act": act, "img": img, "real": real, "cmd": cmd, "ko": cmd * 1.1, "alt": cmd}
        R["id"] = R["episodes"][R["ep"]]
        R["success"] = np.zeros(M, bool)
        return R

    r1, r2 = analyze(fake("promise"), 200), analyze(fake("noise"), 200)
    assert r1["call"] == "PROMISES MOTION", r1["call"]
    assert r2["call"] == "STILL", (r2["call"], r2["primary_D_cm"])
    assert r1["stall_episodes"] == 30 and r1["gate"]["passed"]
    print("selftest ok:", r1["primary_D_cm"]["est"], r2["primary_D_cm"]["est"])


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    out, nb, runs = sys.argv[1], int(sys.argv[2]), sys.argv[4:]
    res = {Path(r).name: analyze(load(r), nb) for r in runs}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["call"], v["primary_D_cm"]["est"], v["primary_D_cm"]["ci95"]) for k, v in res.items()}))


if __name__ == "__main__":
    main()
