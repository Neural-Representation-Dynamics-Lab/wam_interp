"""STALL2 (pre-registered 2026-12-02, before either new run started): are LIBERO-90 failures (65 / 67 end in a
stall) caused by replanning every 8 steps, which cuts each plan before the motion it puts later? Executing 32 steps per
plan instead lets that motion happen.

    python stall2.py <out json> <n_boot> <unused> <K8 run> <K32 run> <K8 reseed run>      (dirs with closed_loop JSONs)

Runs (Faster-WAM native, denoise:0, 600 steps, the 15 LIBERO-90 tasks with >= 1 failure in K8):
  K8        l90-rec-19563, replan 8, trials 0-4 (inits 0-4)
  K32       replan 32, trials 0-4: same inits and episode seeds as K8
  K8n       replan 8, trials 50-54: inits 0-4 (50 init states, trial % 50), new seeds: the noise floor, so regression to
            the mean of failures picked from K8 cancels
Unit = (task, init). Failed units = failed in K8 (selection run).
PRIMARY: rescue = success rate of failed units under K32 - under K8n; 95% bootstrap over failed units, stratified by
task. SESOI 0.1.
  RESCUES     lower CI > 0.1
  NO RESCUE   upper CI < 0.1
  else INCONCLUSIVE
AMENDMENT (2026-12-02 03:10, before any K8n data and with only the log lines of K32 tasks 9 and 30 seen; reason: K32
runs ~12 min per task on a contended node and may hit its 3 h limit, and K8n is split into two jobs): a run argument may
join several run dirs with ',' (outcomes merged); a timed-out run is read from its dir's partial/ copy; units missing
from K32 or K8n are dropped from every arm (counted in units_dropped_incomplete) instead of raising.
DESCRIPTIVE: rates per arm on failed and on K8-successful units; per-task counts; persisting stall incidence among
failures per arm (EEF moves < 2 cm in every 32-step window over the episode's final >= 96 steps; needs episodes.npz).
"""
import json
import sys
from pathlib import Path

import numpy as np

STALL_CM, STALL_STEPS, SESOI = 2.0, 96, 0.1


def outcomes(run):
    """{(task, init): success} and {(task, init): episode key in episodes.npz} for one run."""
    out, keys = {}, {}
    run = Path(run)
    root = run if any(run.glob("closed_loop/*/*/libero_*.json")) else run / "partial"
    for res in sorted(root.glob("closed_loop/*/*/libero_*.json")):
        for k, tr in enumerate(json.loads(res.read_text())["tasks"][0]["trials"]):
            u = (res.parent.parent.name, int(tr["initial_state_index"]))
            assert u not in out, f"{run}: two episodes for {u}"
            out[u], keys[u] = bool(tr["success"]), f"{res.parent.parent.name}__ep{k:03d}"
    return out, keys


def merged(runs):
    """outcomes() over several run dirs of one arm; episode keys are (run dir, key)."""
    out, keys = {}, {}
    for r in runs:
        o, k = outcomes(r)
        assert not set(o) & set(out), f"{r}: units already in another dir of this arm"
        out |= o
        keys |= {u: (r, v) for u, v in k.items()}
    return out, keys


def stalled(eef):
    """Persisting stall: in every 32-step window over the final >= 96 steps the EEF moves < 2 cm."""
    if len(eef) <= STALL_STEPS + 32:
        return False
    d = 100 * np.linalg.norm(eef[32:] - eef[:-32], axis=-1)       # [T-32] cm moved over each 32-step window
    return bool(np.all(d[-STALL_STEPS:] < STALL_CM))


def stall_rate(keys, units):
    """Persisting-stall share of ``units``; None if a run dir lacks episodes.npz (e.g. timed out)."""
    if not units:
        return float("nan")
    files = {r: Path(r) / "episodes.npz" for r, _ in (keys[u] for u in units)}
    if not all(f.exists() for f in files.values()):
        return None
    vals = []
    for r, f in files.items():
        with np.load(f) as z:
            vals += [stalled(z[f"{k}__eef"]) for (rr, k) in (keys[u] for u in units) if rr == r]
    return float(np.mean(vals))


def analyze(k8, k32, k8n, nb, seed=0):
    dropped = sorted(u for u in k8 if u not in k32 or u not in k8n)
    k8 = {u: s for u, s in k8.items() if u in k32 and u in k8n}
    tasks = sorted({t for t, _ in k8})
    failed = [u for u in sorted(k8) if not k8[u]]
    a, b = np.array([k32[u] for u in failed], float), np.array([k8n[u] for u in failed], float)
    strata = [np.flatnonzero([u[0] == t for u in failed]) for t in tasks]
    strata = [s for s in strata if len(s)]
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(nb):
        i = np.concatenate([rng.choice(s, len(s)) for s in strata])
        reps.append(a[i].mean() - b[i].mean())
    est = float(a.mean() - b.mean())
    lo, hi = np.quantile(reps, [0.025, 0.975]).tolist()
    call = "RESCUES" if lo > SESOI else "NO RESCUE" if hi < SESOI else "INCONCLUSIVE"
    ok = [u for u in sorted(k8) if k8[u]]
    per_task = {t: {arm: int(sum(o[u] for u in failed if u[0] == t)) for arm, o in (("K32", k32), ("K8n", k8n))}
                | {"failed_in_K8": int(sum(u[0] == t for u in failed))} for t in tasks}
    return {"units": len(k8), "failed_units": len(failed), "units_dropped_incomplete": [list(u) for u in dropped],
            "primary": {"est": est, "ci95": [lo, hi], "K32_rate": float(a.mean()), "K8n_rate": float(b.mean())},
            "call": call,
            "K8_success_units": {"n": len(ok), "K32": int(sum(k32[u] for u in ok)), "K8n": int(sum(k8n[u] for u in ok))},
            "per_task_failed_units_rescued": per_task}


def selftest():
    rng = np.random.default_rng(1)
    k8 = {(f"t{t}", i): bool(rng.random() < 0.1) for t in range(15) for i in range(5)}
    noise = {u: (rng.random() < 0.15) if not s else s for u, s in k8.items()}           # reseed recovers ~15%
    rescue = {u: (rng.random() < 0.6) if not s else s for u, s in k8.items()}           # K32 recovers ~60%
    r = analyze(k8, rescue, noise, 500)
    assert r["call"] == "RESCUES", r
    r = analyze(k8, dict(noise), noise, 500)
    assert r["call"] == "NO RESCUE", r
    cut = {u: v for u, v in rescue.items() if u[0] not in ("t0", "t1")}                  # K32 timed out on 2 tasks
    r = analyze(k8, cut, noise, 500)
    assert r["call"] == "RESCUES" and len(r["units_dropped_incomplete"]) == 10, r
    eef = np.cumsum(np.full((300, 3), 0.002), 0)
    still = np.concatenate([eef, np.repeat(eef[-1:], 200, 0)])
    assert stalled(still) and not stalled(eef)
    print("selftest ok")


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    out, nb = sys.argv[1], int(sys.argv[2])
    runs = [[Path(r) for r in arg.split(",")] for arg in sys.argv[4:7]]
    (k8, kk8), (k32, kk32), (k8n, kk8n) = (merged(rs) for rs in runs)
    k8 = {u: s for u, s in k8.items() if u[0] in {t for t, _ in k32}}                   # the 15 retested tasks
    res = analyze(k8, k32, k8n, nb)
    failed = [u for u in sorted(k8) if not k8[u]]
    failed = [u for u in failed if u in k32 and u in k8n]
    res["stall_rate_failed_in_arm"] = {arm: stall_rate(kk, [u for u in failed if not o[u]])
                                       for arm, kk, o in (("K8", kk8, k8), ("K32", kk32, k32), ("K8n", kk8n, k8n))}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"call": res["call"], **res["primary"]}))


if __name__ == "__main__":
    main()
