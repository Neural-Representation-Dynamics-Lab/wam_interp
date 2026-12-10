"""DREAM1 (pre-registered 2026-12-02, before the run): eyes closed, closed loop. Can the policy finish LIBERO-Goal
tasks when after t = 0 it never sees the camera again, only its own imagined frames (real proprio throughout)?

    python dream1_analysis.py <out json> <n_boot> <unused> <run dir> [<run dir> ...]
    python dream1_analysis.py selftest

Arms (FutureControlAdapter, native one-pass video cache, replan every 16 steps, horizon 32, max 400 steps; LIBERO-Goal
tasks 0-9 x trials 0-9, same env seeds in every arm):
  camera   'denoise:0'   native
  dream    'eyes:dream'  every replan after the first sees frame 4 (= step 16) of the decoded video the previous call
                         generated, from the image that call saw (chained: eyes closed after t = 0); same seed as the
                         action call
  frozen   'eyes:frozen' every replan after the first sees the t = 0 camera image
Unit: episode; paired by (task, trial); 95% CI from a bootstrap over TASKS (all trials of a resampled task together).

PRIMARY: D = success(dream) - success(camera).   SECONDARY (pre-listed): F = success(dream) - success(frozen).
GATE (else NO-RANGE): success(camera) >= 0.85 and success(camera) - success(frozen) >= 0.30 (point estimates): the
image must matter under real proprio, or the test cannot tell imagination from no image.
CALLS (smallest effect of interest 0.10):
  EYES-CLOSED  D lower CI > -0.10                       (non-inferior to the camera within 10 points)
  HARMFUL      D upper CI < -0.10 and F upper CI < -0.10 (its imagination is worse than a frozen image)
  USELESS      D upper CI < -0.10 and F upper CI < 0.10
  PARTIAL      D upper CI < -0.10 and F lower CI > 0.10 (helps over a frozen image, loses to the camera)
  else INCONCLUSIVE
CHECKS (all must hold, else no call): every arm has the same (task, trial) set; camera calls carry no eye_gap; in the
dream and frozen arms the first call of an episode has none and every later call has one; dream eye gaps are > 0.
EXPLORATORY: eye_gap (mean |image used - camera image|, gray levels; left = agentview, right = wrist) by replan index,
per arm, split by success; steps per success on (task, trial) pairs that succeed in both camera and dream.
"""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("camera", "dream", "frozen")
MARGIN = 0.10
SIDES = ("all", "left", "right")


def arm_of(meta: dict) -> str:
    fc = meta["future_control"]
    if (fc["denoise_steps"], fc["average_n"], fc["stale_every"]) != (0, 1, 1) or fc["recipient_prompt"] is not None:
        raise ValueError(f"not a DREAM1 arm: {fc}")
    return {"camera": "camera", "dream": "dream", "frozen": "frozen"}[fc["eyes"]]


def load(runs: list[Path]) -> dict:
    """{arm: {(task, trial): episode}} from closed_loop/<suite>-t<task>/<cond>/libero_*.json (partial/ if timed out)."""
    eps: dict = {a: {} for a in ARMS}
    for run in runs:
        root = run if any(run.glob("closed_loop/*/*/libero_*.json")) else run / "partial"
        for res in sorted(root.glob("closed_loop/*/*/libero_*.json")):
            for task in json.loads(res.read_text())["tasks"]:
                for t in task["trials"]:
                    meta = t["inference_metadata"]
                    arm, key = arm_of(meta[0]), (int(t["task_id"]), int(t["trial_index"]))
                    if key in eps[arm]:
                        raise ValueError(f"duplicate episode {arm} {key}")
                    eps[arm][key] = {"task": key[0], "success": bool(t["success"]), "steps": int(t["policy_steps"]),
                                     "gaps": [m["eye_gap"] for m in meta]}
    return eps


def checks(eps: dict) -> dict:
    keys = [set(eps[a]) for a in ARMS]
    out = {"same_episodes": keys[0] == keys[1] == keys[2] and len(keys[0]) > 0,
           "camera_no_gap": all(g is None for e in eps["camera"].values() for g in e["gaps"])}
    for a in ("dream", "frozen"):
        out[f"{a}_gap_pattern"] = all(e["gaps"][0] is None and all(g is not None for g in e["gaps"][1:])
                                      for e in eps[a].values())
    out["dream_gap_positive"] = all(g["all"] > 0 for e in eps["dream"].values() for g in e["gaps"][1:] if g is not None)
    return out


def rates(eps: dict, tasks) -> dict:
    return {a: float(np.mean([e["success"] for t in tasks for e in by_task(eps[a])[t]])) for a in ARMS}


def by_task(arm_eps: dict) -> dict:
    out: dict = {}
    for e in arm_eps.values():
        out.setdefault(e["task"], []).append(e)
    return out


def boot(eps: dict, nb: int, seed: int) -> dict:
    tasks = sorted(by_task(eps["camera"]))
    rng = np.random.default_rng(seed)
    draws = {"D": [], "F": []}
    for _ in range(nb):
        r = rates(eps, rng.choice(tasks, len(tasks)))
        draws["D"].append(r["dream"] - r["camera"])
        draws["F"].append(r["dream"] - r["frozen"])
    r = rates(eps, tasks)
    est = {"D": r["dream"] - r["camera"], "F": r["dream"] - r["frozen"]}
    return {k: {"est": est[k], "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
            for k, v in draws.items()}


def call(r: dict, b: dict) -> str:
    if r["camera"] < 0.85 or r["camera"] - r["frozen"] < 0.30:
        return "NO-RANGE"
    (dl, du), (fl, fu) = b["D"]["ci95"], b["F"]["ci95"]
    if dl > -MARGIN:
        return "EYES-CLOSED"
    if du < -MARGIN:
        if fu < -MARGIN:
            return "HARMFUL"
        if fu < MARGIN:
            return "USELESS"
        if fl > MARGIN:
            return "PARTIAL"
    return "INCONCLUSIVE"


def exploratory(eps: dict) -> dict:
    out: dict = {}
    for a in ("dream", "frozen"):
        for outcome in (True, False):
            rows = [e["gaps"][1:] for e in eps[a].values() if e["success"] == outcome]
            n = max((len(g) for g in rows), default=0)
            out[f"{a}/{'success' if outcome else 'failure'}"] = [
                {"replan": i + 1, "n": len(v), **{s: float(np.median([g[s] for g in v])) for s in SIDES}}
                for i in range(n) if (v := [g[i] for g in rows if len(g) > i])]
    both = [k for k in eps["camera"] if eps["camera"][k]["success"] and eps["dream"][k]["success"]]
    out["steps_both_succeed"] = {"n": len(both), **{a: float(np.mean([eps[a][k]["steps"] for k in both] or [np.nan]))
                                                     for a in ("camera", "dream")}}
    return out


def analyze(eps: dict, nb: int, seed: int) -> dict:
    c = checks(eps)
    if not all(c.values()):
        return {"call": "CHECKS-FAILED", "checks": c}
    tasks = sorted(by_task(eps["camera"]))
    r = rates(eps, tasks)
    b = boot(eps, nb, seed)
    per_task = {int(t): {a: float(np.mean([e["success"] for e in by_task(eps[a])[t]])) for a in ARMS} for t in tasks}
    return {"call": call(r, b), "checks": c, "success": r, **b,
            "episodes_per_arm": len(eps["camera"]), "per_task": per_task, "exploratory": exploratory(eps)}


def fake(rate: dict, tasks: int = 10, trials: int = 10, calls: int = 4) -> dict:
    """Planted episodes: arm a succeeds in round(rate[a] * trials) trials of every task (no sampling noise)."""
    eps: dict = {a: {} for a in ARMS}
    for a in ARMS:
        k = round(rate[a] * trials)
        for t in range(tasks):
            for i in range(trials):
                gap = [None] + [None if a == "camera" else {"all": 5.0, "left": 3.0, "right": 7.0}] * (calls - 1)
                eps[a][(t, i)] = {"task": t, "success": i < k, "steps": 120, "gaps": gap}
    return eps


def selftest():
    cases = [({"camera": 0.9, "dream": 0.9, "frozen": 0.1}, "EYES-CLOSED"),
             ({"camera": 0.9, "dream": 0.5, "frozen": 0.1}, "PARTIAL"),
             ({"camera": 0.9, "dream": 0.1, "frozen": 0.1}, "USELESS"),
             ({"camera": 0.9, "dream": 0.0, "frozen": 0.3}, "HARMFUL"),
             ({"camera": 0.9, "dream": 0.3, "frozen": 0.8}, "NO-RANGE"),       # frozen image works: no range
             ({"camera": 0.7, "dream": 0.7, "frozen": 0.1}, "NO-RANGE")]       # camera itself too weak
    for rate, want in cases:
        got = analyze(fake(rate), 500, 0)["call"]
        assert got == want, (rate, got, want)
    # task spread: dream equals camera on average but fails whole tasks -> wide CI, not EYES-CLOSED
    eps = fake({"camera": 0.9, "dream": 0.9, "frozen": 0.1})
    for (t, i), e in eps["dream"].items():
        e["success"] = t % 2 == 0 and i < 9 or t % 2 == 1 and i < 9 and t < 2
    assert analyze(eps, 500, 0)["call"] != "EYES-CLOSED"
    bad = fake({"camera": 0.9, "dream": 0.9, "frozen": 0.1})
    bad["dream"][(0, 0)]["gaps"][2] = None
    assert analyze(bad, 100, 0)["call"] == "CHECKS-FAILED"
    del bad["dream"][(0, 0)]
    assert not checks(bad)["same_episodes"]
    print("selftest ok")


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    selftest()
    out, nb, runs = Path(sys.argv[1]), int(sys.argv[2]), [Path(r) for r in sys.argv[4:]]
    res = analyze(load(runs), nb, 0)
    res["runs"] = [str(r) for r in runs]
    out.write_text(json.dumps(res, indent=1))
    keys = ("call", "success", "D", "F", "episodes_per_arm", "checks")
    print(json.dumps({k: res[k] for k in keys if k in res}, indent=1))


if __name__ == "__main__":
    main()
