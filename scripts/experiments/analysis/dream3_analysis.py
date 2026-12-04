"""DREAM3 (pre-registered 2026-12-03, before the run): does eyes-closed control survive long horizons? On LIBERO-Goal
(episodes ~100 steps, ~6 chained imaginations) the policy with its eyes closed after t = 0 is a few points below the
camera (DREAM1 + DREAM2 pooled: 0.895 vs 0.97). LIBERO-10 tasks run up to 700 steps (20-40 chained imaginations).

    python dream3_analysis.py <out json> <n_boot> <unused> <run dir> [<run dir> ...] --goal <LIBERO-Goal run dir> ...
    python dream3_analysis.py selftest

Arms (FutureControlAdapter, native one-pass video cache, replan every 16 steps, horizon 32, max 700 steps; LIBERO-10
tasks 0-9 x trials 0-9; same env seeds in both arms):
  camera   'denoise:0'    native
  dream    'eyes:dream'   every replan after the first sees frame 4 of the video the previous call imagined (chained)
Unit: episode; paired by (task, trial); 95% CI from a bootstrap over TASKS (all trials of a resampled task together).

PRIMARY: D = success(dream) - success(camera). SESOI 0.10.
  EYES-CLOSED   D lower CI > -0.10
  BELOW-CAMERA  D upper CI < -0.10
  else INCONCLUSIVE
GATE (else NO-RANGE): success(camera) >= 0.80.
SECONDARY 1 (horizon across suites): X = D(LIBERO-10) - D(LIBERO-Goal: DREAM1 + DREAM2 camera / dream arms, --goal dirs),
each study's tasks resampled independently. WORSE-WITH-HORIZON if X upper CI < 0; SAME if X CI inside [-0.10, 0.10];
else UNRESOLVED.
SECONDARY 2 (horizon within the suite): among starts the camera completes, split each task's starts at the median of
the camera's steps (long = above the median); H = mean over tasks with both halves of success(dream | long) -
success(dream | short); bootstrap over tasks. Reported with estimate and CI, no call.
CHECKS (all must hold, else no call): both arms have the same (task, trial) set; camera calls carry no eye_gap; in the
dream arm the first call of an episode has none and every later call has one; dream gaps are > 0.
EXPLORATORY: dream eye_gap (gray levels; left = agentview, right = wrist) by replan index split by success; the policy
step at which dream episodes that fail stop changing (all failures run to 700).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dream2_analysis as d2  # noqa: E402

ARMS = ("camera", "dream")
MARGIN = 0.10
SIDES = ("all", "left", "right")


def checks(eps: dict) -> dict:
    return {"same_episodes": set(eps["camera"]) == set(eps["dream"]) and len(eps["camera"]) > 0,
            "camera_no_gap": all(g is None for e in eps["camera"].values() for g in e["gaps"]),
            "dream_gap_pattern": all(e["gaps"][0] is None and all(g is not None for g in e["gaps"][1:])
                                     for e in eps["dream"].values()),
            "dream_gap_positive": all(g["all"] > 0 for e in eps["dream"].values() for g in e["gaps"][1:] if g)}


def by_task(eps: dict) -> dict:
    """{task: [(camera episode, dream episode)]} paired by (task, trial)."""
    out: dict = {}
    for k, c in eps["camera"].items():
        out.setdefault(c["task"], []).append((c, eps["dream"][k]))
    return out


def d_of(pairs: dict, tasks) -> float:
    rows = [p for t in tasks for p in pairs[t]]
    return float(np.mean([d["success"] for _, d in rows]) - np.mean([c["success"] for c, _ in rows]))


def h_of(pairs: dict, tasks) -> float:
    per = []
    for t in tasks:
        ok = [(c["steps"], d["success"]) for c, d in pairs[t] if c["success"]]
        med = np.median([s for s, _ in ok]) if ok else np.nan
        long, short = [x for s, x in ok if s > med], [x for s, x in ok if s <= med]
        if long and short:
            per.append(np.mean(long) - np.mean(short))
    if not per:
        raise ValueError("no task has camera successes on both sides of its median length")
    return float(np.mean(per))


def draws(fn, pairs: dict, nb: int, rng) -> np.ndarray:
    tasks = sorted(pairs)
    return np.array([fn(pairs, rng.choice(tasks, len(tasks))) for _ in range(nb)])


def ci(est: float, x: np.ndarray) -> dict:
    return {"est": est, "ci95": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]}


def call(camera: float, d: dict) -> str:
    if camera < 0.80:
        return "NO-RANGE"
    lo, hi = d["ci95"]
    return "EYES-CLOSED" if lo > -MARGIN else "BELOW-CAMERA" if hi < -MARGIN else "INCONCLUSIVE"


def call_x(x: dict) -> str:
    lo, hi = x["ci95"]
    return "WORSE-WITH-HORIZON" if hi < 0 else "SAME" if -MARGIN <= lo and hi <= MARGIN else "UNRESOLVED"


def gap_curves(eps: dict) -> dict:
    out = {}
    for outcome in (True, False):
        rows = [e["gaps"][1:] for e in eps["dream"].values() if e["success"] == outcome]
        n = max((len(g) for g in rows), default=0)
        out["success" if outcome else "failure"] = [
            {"replan": i + 1, "n": len(v), **{s: float(np.median([g[s] for g in v])) for s in SIDES}}
            for i in range(n) if (v := [g[i] for g in rows if len(g) > i])]
    return out


def analyze(eps: dict, goal: dict, nb: int, seed: int) -> dict:
    c = checks(eps)
    if not all(c.values()):
        return {"call": "CHECKS-FAILED", "checks": c}
    if set(goal["camera"]) != set(goal["dream"]) or not goal["camera"]:
        raise ValueError("LIBERO-Goal camera / dream arms differ")
    rng = np.random.default_rng(seed)
    pairs, gpairs = by_task(eps), by_task(goal)
    rate = {a: float(np.mean([e["success"] for e in eps[a].values()])) for a in ARMS}
    dd, dg = draws(d_of, pairs, nb, rng), draws(d_of, gpairs, nb, rng)
    d = ci(d_of(pairs, sorted(pairs)), dd)
    dgoal = ci(d_of(gpairs, sorted(gpairs)), dg)
    x = ci(d["est"] - dgoal["est"], dd - dg)
    h = ci(h_of(pairs, sorted(pairs)), draws(h_of, pairs, nb, rng))
    return {"call": call(rate["camera"], d), "checks": c, "success": rate, "D": d,
            "D_goal": dgoal | {"episodes_per_arm": len(goal["camera"])}, "X": x | {"call": call_x(x)}, "H": h,
            "episodes_per_arm": len(eps["camera"]), "exploratory": {"gaps": gap_curves(eps), "steps": {
                a: {"success_mean": float(np.mean([e["steps"] for e in eps[a].values() if e["success"]] or [np.nan]))}
                for a in ARMS}}}


def fake(rate: dict, tasks: int, trials: int, steps) -> dict:
    """Planted episodes: arm a succeeds in round(rate[a] * trials) trials of every task; camera steps from steps(i)."""
    eps: dict = {a: {} for a in rate}
    for a in rate:
        k = round(rate[a] * trials)
        for t in range(tasks):
            for i in range(trials):
                gap = [None] + [None if a == "camera" else {"all": 5.0, "left": 3.0, "right": 7.0}] * 3
                eps[a][(t, i)] = {"task": t, "success": i < k, "steps": steps(i), "gaps": gap}
    return eps


def selftest():
    goal = fake({"camera": 1.0, "dream": 0.9}, 10, 20, lambda i: 100)
    for rate, want in (({"camera": 0.9, "dream": 0.9}, "EYES-CLOSED"), ({"camera": 0.9, "dream": 0.5}, "BELOW-CAMERA"),
                       ({"camera": 0.7, "dream": 0.7}, "NO-RANGE")):
        got = analyze(fake(rate, 10, 10, lambda i: 300 + i), goal, 300, 0)["call"]
        assert got == want, (rate, got, want)
    res = analyze(fake({"camera": 0.9, "dream": 0.5}, 10, 10, lambda i: 300 + i), goal, 300, 0)
    assert abs(res["X"]["est"] - (-0.4 + 0.1)) < 1e-9 and res["X"]["call"] == "WORSE-WITH-HORIZON"
    assert analyze(fake({"camera": 0.9, "dream": 0.8}, 10, 10, lambda i: 300 + i), goal, 300, 0)["X"]["call"] == "SAME"
    # horizon within the suite: dream fails exactly the starts the camera needs long for -> H = -1
    eps = fake({"camera": 1.0, "dream": 1.0}, 10, 10, lambda i: 200 + 10 * i)
    for (t, i), e in eps["dream"].items():
        e["success"] = i < 5
    assert analyze(eps, goal, 300, 0)["H"]["est"] == -1.0
    eps = fake({"camera": 1.0, "dream": 0.5}, 10, 10, lambda i: 200 + 10 * (9 - i))     # fails the short ones -> +1
    assert analyze(eps, goal, 300, 0)["H"]["est"] == 1.0
    bad = fake({"camera": 0.9, "dream": 0.9}, 10, 10, lambda i: 300 + i)
    bad["dream"][(0, 0)]["gaps"][2] = None
    assert analyze(bad, goal, 50, 0)["call"] == "CHECKS-FAILED"
    print("selftest ok")


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    selftest()
    args = sys.argv[4:]
    names = [Path(a).name for a in args]                         # replan_cpu.sbatch prefixes every arg with kv_results/
    cut = names.index("--goal")
    runs, goal_runs = [Path(r) for r in args[:cut]], [Path(r) for r in args[cut + 1:]]
    res = analyze(d2.load(runs, ARMS), d2.load(goal_runs, ARMS), int(sys.argv[2]), 0)
    res["runs"], res["goal_runs"] = [str(r) for r in runs], [str(r) for r in goal_runs]
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("call", "success", "D", "D_goal", "X", "H", "episodes_per_arm", "checks")
                      if k in res}, indent=1))


if __name__ == "__main__":
    main()
