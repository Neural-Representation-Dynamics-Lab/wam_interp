"""DREAM2 (pre-registered 2026-12-03, before the run): is an imagined present better than a real past? DREAM1 closed
the eyes after t = 0 (86/100 vs camera 96, frozen t = 0 image 0). Here the 'delayed' arm sees the REAL camera image of
the previous replan (16 steps old) and the 'dream' arm sees the video expert's prediction of the present (frame 4 of
its previous imagined video, chained). Real proprio throughout.

    python dream2_analysis.py <out json> <n_boot> <unused> <run dir> [<run dir> ...] [--dream1 <run dir> ...]
    python dream2_analysis.py selftest

Arms (FutureControlAdapter, native one-pass video cache, replan every 16 steps, horizon 32, max 400 steps; LIBERO-Goal
tasks 0-9 x trials 10-19 = initial states DREAM1 did not use; same env seeds in every arm):
  camera   'denoise:0'      native
  dream    'eyes:dream'     as DREAM1
  delayed  'eyes:delayed'   every replan after the first sees the camera image the previous replan saw
Unit: episode; paired by (task, trial); 95% CI from a bootstrap over TASKS (all trials of a resampled task together).

PRIMARY: G = success(dream) - success(delayed). SESOI 0.10.
  IMAGINED-PRESENT-WINS  G lower CI > 0.10
  REAL-PAST-WINS         G upper CI < -0.10
  EQUIVALENT             G CI inside [-0.10, 0.10]
  else INCONCLUSIVE
GATE (else NO-RANGE): success(camera) >= 0.85.
SECONDARY 1 (replicates C43): D = success(dream) - success(camera) on DREAM2 alone and pooled with DREAM1's camera and
dream arms (--dream1 dirs; 200 episodes, a resampled task brings its trials from both runs): EYES-CLOSED if lower CI >
-0.10, BELOW-CAMERA if upper CI < -0.10, else INCONCLUSIVE.
SECONDARY 2: L = success(delayed) - success(camera), estimate and CI.
CHECKS (all must hold, else no call): every arm has the same (task, trial) set; camera calls carry no eye_gap; in the
dream and delayed arms the first call of an episode has none and every later call has one; their gaps are > 0.
EXPLORATORY: eye_gap (gray levels; left = agentview, right = wrist) by replan index per arm, split by success: whether
the delayed image is as far from the camera, in pixels, as the dream image (pixel error matched, timing differs).
"""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("camera", "dream", "delayed")
MARGIN = 0.10
SIDES = ("all", "left", "right")


def load(runs: list[Path], arms) -> dict:
    """{arm: {(task, trial): episode}} from closed_loop/<suite>-t<task>/<cond>/libero_*.json (partial/ if timed out)."""
    eps: dict = {a: {} for a in arms}
    for run in runs:
        root = run if any(run.glob("closed_loop/*/*/libero_*.json")) else run / "partial"
        for res in sorted(root.glob("closed_loop/*/*/libero_*.json")):
            for task in json.loads(res.read_text())["tasks"]:
                for t in task["trials"]:
                    meta = t["inference_metadata"]
                    fc = meta[0]["future_control"]
                    if (fc["denoise_steps"], fc["average_n"], fc["stale_every"]) != (0, 1, 1) or fc["recipient_prompt"]:
                        raise ValueError(f"not a DREAM arm: {fc}")
                    if fc["eyes"] not in arms:
                        continue
                    arm, key = fc["eyes"], (int(t["task_id"]), int(t["trial_index"]))
                    if key in eps[arm]:
                        raise ValueError(f"duplicate episode {arm} {key}")
                    eps[arm][key] = {"task": key[0], "success": bool(t["success"]), "steps": int(t["policy_steps"]),
                                     "gaps": [m["eye_gap"] for m in meta]}
    return eps


def checks(eps: dict) -> dict:
    keys = [set(eps[a]) for a in ARMS]
    out = {"same_episodes": keys[0] == keys[1] == keys[2] and len(keys[0]) > 0,
           "camera_no_gap": all(g is None for e in eps["camera"].values() for g in e["gaps"])}
    for a in ("dream", "delayed"):
        out[f"{a}_gap_pattern"] = all(e["gaps"][0] is None and all(g is not None for g in e["gaps"][1:])
                                      for e in eps[a].values())
        out[f"{a}_gap_positive"] = all(g["all"] > 0 for e in eps[a].values() for g in e["gaps"][1:] if g is not None)
    return out


def boot_diff(eps: dict, a: str, b: str, nb: int, seed: int) -> dict:
    """success(a) - success(b), bootstrap over tasks (a task's episodes from every run come together)."""
    by = {}
    for arm in (a, b):
        for k, e in eps[arm].items():
            by.setdefault(e["task"], {a: [], b: []})[arm].append(e["success"])
    tasks = sorted(by)
    diff = lambda ts: np.mean([s for t in ts for s in by[t][a]]) - np.mean([s for t in ts for s in by[t][b]])
    rng = np.random.default_rng(seed)
    draws = [diff(rng.choice(tasks, len(tasks))) for _ in range(nb)]
    return {"est": float(diff(tasks)), "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}


def call_primary(camera: float, g: dict) -> str:
    if camera < 0.85:
        return "NO-RANGE"
    lo, hi = g["ci95"]
    if lo > MARGIN:
        return "IMAGINED-PRESENT-WINS"
    if hi < -MARGIN:
        return "REAL-PAST-WINS"
    if -MARGIN <= lo and hi <= MARGIN:
        return "EQUIVALENT"
    return "INCONCLUSIVE"


def call_d(d: dict) -> str:
    lo, hi = d["ci95"]
    return "EYES-CLOSED" if lo > -MARGIN else "BELOW-CAMERA" if hi < -MARGIN else "INCONCLUSIVE"


def gap_curves(eps: dict) -> dict:
    out: dict = {}
    for a in ("dream", "delayed"):
        for outcome in (True, False):
            rows = [e["gaps"][1:] for e in eps[a].values() if e["success"] == outcome]
            n = max((len(g) for g in rows), default=0)
            out[f"{a}/{'success' if outcome else 'failure'}"] = [
                {"replan": i + 1, "n": len(v), **{s: float(np.median([g[s] for g in v])) for s in SIDES}}
                for i in range(n) if (v := [g[i] for g in rows if len(g) > i])]
    return out


def analyze(eps: dict, d1: dict | None, nb: int, seed: int) -> dict:
    c = checks(eps)
    if not all(c.values()):
        return {"call": "CHECKS-FAILED", "checks": c}
    rate = {a: float(np.mean([e["success"] for e in eps[a].values()])) for a in ARMS}
    g = boot_diff(eps, "dream", "delayed", nb, seed)
    d = boot_diff(eps, "dream", "camera", nb, seed)
    out = {"call": call_primary(rate["camera"], g), "checks": c, "success": rate, "G": g,
           "D": d | {"call": call_d(d)}, "L": boot_diff(eps, "delayed", "camera", nb, seed),
           "episodes_per_arm": len(eps["camera"]), "exploratory": gap_curves(eps)}
    if d1 is not None:
        if set(d1["camera"]) != set(d1["dream"]) or set(d1["camera"]) & set(eps["camera"]):
            raise ValueError("DREAM1 arms differ, or share episodes with DREAM2")
        pooled = {a: {("d1",) + k: e for k, e in d1[a].items()} | {("d2",) + k: e for k, e in eps[a].items()}
                  for a in ("camera", "dream")}
        dp = boot_diff(pooled, "dream", "camera", nb, seed)
        out["D_pooled"] = dp | {"call": call_d(dp), "episodes_per_arm": len(pooled["camera"])}
    return out


def fake(rate: dict, tasks: int = 10, trials: int = 10, calls: int = 4, first: int = 10) -> dict:
    """Planted episodes: arm a succeeds in round(rate[a] * trials) trials of every task (no sampling noise)."""
    eps: dict = {a: {} for a in rate}
    for a in rate:
        k = round(rate[a] * trials)
        for t in range(tasks):
            for i in range(trials):
                gap = [None] + [None if a == "camera" else {"all": 5.0, "left": 3.0, "right": 7.0}] * (calls - 1)
                eps[a][(t, first + i)] = {"task": t, "success": i < k, "steps": 120, "gaps": gap}
    return eps


def selftest():
    cases = [({"camera": 0.9, "dream": 0.9, "delayed": 0.3}, "IMAGINED-PRESENT-WINS"),
             ({"camera": 0.9, "dream": 0.5, "delayed": 0.9}, "REAL-PAST-WINS"),
             ({"camera": 0.9, "dream": 0.8, "delayed": 0.8}, "EQUIVALENT"),
             ({"camera": 0.7, "dream": 0.7, "delayed": 0.1}, "NO-RANGE")]
    for rate, want in cases:
        got = analyze(fake(rate), None, 500, 0)["call"]
        assert got == want, (rate, got, want)
    # task spread: delayed equals dream in 8 tasks and fails 2 completely (G 0.18) -> the task CI reaches 0: INCONCLUSIVE
    eps = fake({"camera": 0.9, "dream": 0.9, "delayed": 0.9})
    for (t, i), e in eps["delayed"].items():
        e["success"] = e["success"] and t >= 2
    assert analyze(eps, None, 500, 0)["call"] == "INCONCLUSIVE"
    # pooled D: DREAM1-like D = -0.2 plus DREAM2 D = 0 -> 200 episodes per arm, pooled D = mean of the two = -0.1
    d1 = fake({"camera": 1.0, "dream": 0.8}, first=0)
    res = analyze(fake({"camera": 0.9, "dream": 0.9, "delayed": 0.3}), d1, 500, 0)
    assert res["D_pooled"]["episodes_per_arm"] == 200 and abs(res["D_pooled"]["est"] + 0.1) < 1e-9
    assert res["D"]["call"] == "EYES-CLOSED" and abs(res["L"]["est"] + 0.6) < 1e-9
    bad = fake({"camera": 0.9, "dream": 0.9, "delayed": 0.3})
    bad["delayed"][(0, 10)]["gaps"][2] = None
    assert analyze(bad, None, 100, 0)["call"] == "CHECKS-FAILED"
    del bad["dream"][(0, 10)]
    assert not checks(bad)["same_episodes"]
    try:
        analyze(fake({"camera": 0.9, "dream": 0.9, "delayed": 0.3}), fake({"camera": 1.0, "dream": 0.8}), 10, 0)
        raise AssertionError("overlapping DREAM1 / DREAM2 episodes must raise")
    except ValueError:
        pass
    print("selftest ok")


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    selftest()
    args = sys.argv[4:]
    names = [Path(a).name for a in args]                         # replan_cpu.sbatch prefixes every arg with kv_results/
    cut = names.index("--dream1") if "--dream1" in names else len(args)
    runs, d1_runs = [Path(r) for r in args[:cut]], [Path(r) for r in args[cut + 1:]]
    d1 = load(d1_runs, ("camera", "dream")) if d1_runs else None
    res = analyze(load(runs, ARMS), d1, int(sys.argv[2]), 0)
    res["runs"], res["dream1_runs"] = [str(r) for r in runs], [str(r) for r in d1_runs]
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
    keys = ("call", "success", "G", "D", "D_pooled", "L", "episodes_per_arm", "checks")
    print(json.dumps({k: res[k] for k in keys if k in res}, indent=1))


if __name__ == "__main__":
    main()
