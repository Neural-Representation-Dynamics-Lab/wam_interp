"""STALL3 (pre-registered 2026-12-02, before stall2-k8n / stall2-k32 produced any data): confirmatory test of the
STALL1 lead "in failure stalls the imagined arm moves against the plan's own commanded direction" on fresh episodes.

    python stall3.py <out json> <n_boot> <unused> <K8n run> [<K32 run>]
    python stall3.py selftest

Data: stall2-k8n (LIBERO-90, replan 8, trials 50-54 = inits 0-4 with new seeds, the 15 tasks with >= 1 failure in
l90-rec-19563); stall2-k32 (replan 32) is descriptive only. Chunks, u, stall labels and D exactly as frozen stall1.py
(b56e7078e58b8d8c): D = mean over persisting-stall chunks of 100 (img[+32] - real[+32]) . u (cm).
PRIMARY (K8n): D, 95% bootstrap over episodes stratified by task. SESOI 0.5 cm.
  BACKWARD CONFIRMED  upper CI < -0.5
  NOT REPLICATED      lower CI > -0.5
  else INCONCLUSIVE
  GATE as STALL1 (corr(real.u, act.u) on moving chunks >= 0.5, >= 10 stall episodes), else no call.
AMENDMENT (2026-12-02 03:10, before any K8n data): K8n runs as two jobs; a run argument may join several run dirs
with ',' (readouts concatenated, episode ids kept per dir).
SECONDARY 1 (probe shrinkage): a probe pulled toward typical motion reads img ~ l * typical + (1 - l) * real, which can
only point backward if typical motion does. typical = task_mean (cross-fold mean executed displacement at the same
task and step). Report 100 task_mean[+32] . u over stall chunks; SHRINKAGE EXCLUDED if its lower CI > 0 while D < 0.
SECONDARY 2 (another imagination seed): Ds = mean over stall chunks of 100 (sib[+32] - real[+32]) . u; the backward
reading belongs to the imagination given the state, not to one seed, if Ds upper CI < 0.
"""
import json
import sys
from pathlib import Path

import numpy as np

import stall1 as S

SESOI = 0.5


def load(arg):
    """S.load over ','-joined run dirs, concatenated (ep re-indexed into the joined episode list)."""
    parts = []
    for r in arg.split(","):
        run = Path(r)
        P = S.load(run)
        with np.load(run / "readouts.npz") as z:
            P |= {k: z[k] for k in ("sib", "task_mean")}
        parts.append(P)
    if len(parts) == 1:
        return parts[0]
    keys = ("t", "task", "act", "img", "real", "cmd", "ko", "alt", "sib", "task_mean", "id", "success")
    R = {k: np.concatenate([P[k] for P in parts]) for k in keys}
    R["offs"] = parts[0]["offs"]
    assert all(np.array_equal(P["offs"], R["offs"]) for P in parts)
    R["episodes"] = np.concatenate([P["episodes"] for P in parts])
    R["ep"] = np.concatenate([P["ep"] + sum(len(Q["episodes"]) for Q in parts[:i]) for i, P in enumerate(parts)])
    assert len(set(R["episodes"])) == len(R["episodes"]), "an episode id repeats across dirs"
    return R


def analyze(R, nb):
    base = S.analyze(R, nb)
    lab = S.label(R)
    st = lab == "stall"
    a, j = S.along(R)
    c = R["cmd"][:, j]
    u = c / np.where(np.linalg.norm(c, axis=-1) > 1e-6, np.linalg.norm(c, axis=-1), np.nan)[:, None]
    tm = 100 * np.einsum("md,md->m", R["task_mean"][:, j], u)
    ds = 100 * np.einsum("md,md->m", R["sib"][:, j] - R["real"][:, j], u)
    lo, hi = base["primary_D_cm"]["ci95"]
    call = ("no call (gate failed)" if not base["gate"]["passed"] else "BACKWARD CONFIRMED" if hi < -SESOI else
            "NOT REPLICATED" if lo > -SESOI else "INCONCLUSIVE")
    shrink = S.mean_ci(tm, st, R, nb)
    sib = S.mean_ci(ds, st, R, nb)
    return {"call": call, "D": base["primary_D_cm"], "gate": base["gate"],
            "task_mean_along_u_stall": shrink,
            "shrinkage_excluded": bool(shrink["ci95"][0] > 0 and base["primary_D_cm"]["est"] < 0),
            "D_sib": sib, "sib_backward": bool(sib["ci95"][1] < 0),
            "stall1": {k: base[k] for k in ("stall_chunks", "stall_episodes", "failed_episodes", "D_moving_cm",
                                            "along_u", "probe_free_units")}}


def selftest():
    rng = np.random.default_rng(3)
    offs = np.arange(4, 33, 4)

    def fake(kind):
        n_ep, n_ch = 30, 20
        ep, t = np.repeat(np.arange(n_ep), n_ch), np.tile(np.arange(n_ch) * 8, n_ep)
        task = np.repeat(np.arange(n_ep) % 6, n_ch)
        M = len(ep)
        u = rng.normal(size=(M, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        ramp = (offs / 32.0)[None, :, None]
        move = (np.tile(np.arange(n_ch), n_ep) < 8)[:, None, None]
        act = move * rng.uniform(0.03, 0.09, (M, 1, 1)) * ramp * u[:, None] + 0.001 * rng.normal(size=(M, 8, 3))
        real = act + 0.005 * rng.normal(size=(M, 8, 3))
        typical = (0.03 if kind == "backward" else -0.03) * ramp * u[:, None]
        img = real - 0.02 * ramp * u[:, None] if kind == "backward" else 0.5 * typical + 0.5 * real
        R = {"ep": ep, "t": t, "task": task, "offs": offs, "episodes": np.array([f"t{q % 6}__ep{q:03d}" for q in range(n_ep)]),
             "act": act, "img": img, "sib": img + 0.002 * rng.normal(size=(M, 8, 3)), "real": real,
             "task_mean": typical, "cmd": 4.0 * ramp * u[:, None], "ko": 3.0 * ramp * u[:, None], "alt": 4.0 * ramp * u[:, None]}
        R["id"] = R["episodes"][R["ep"]]
        R["success"] = np.zeros(M, bool)
        return R

    b, s = analyze(fake("backward"), 200), analyze(fake("shrink"), 200)
    assert b["call"] == "BACKWARD CONFIRMED" and b["shrinkage_excluded"] and b["sib_backward"], b
    assert s["call"] == "BACKWARD CONFIRMED" and not s["shrinkage_excluded"], s     # shrinkage alone also reads backward
    print("selftest ok", b["D"]["est"], s["D"]["est"], s["task_mean_along_u_stall"]["est"])


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    out, nb, runs = sys.argv[1], int(sys.argv[2]), sys.argv[4:]
    res = {r: analyze(load(r), nb) for r in runs}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["call"], v["D"]["est"], v["D"]["ci95"], v["shrinkage_excluded"]) for k, v in res.items()}))


if __name__ == "__main__":
    main()
