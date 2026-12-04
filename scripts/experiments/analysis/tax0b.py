"""TAX0b (pre-registered 2026-11-25 before the capture ran; a new test, not a rescue of TAX0's failed gate): TAX0's
known-answer check failed (the imagination under task k+1's instruction was called k+1 in 0.525 of chunks). Is the
labeller or the imagination responsible? From the same 40 starts (LIBERO-Goal tasks 0-9 x starts 0-3), real futures
of the told task and two other tasks (offsets 1, 5) were filmed, each with the native imagination (one-step x0) under
that task's instruction.

    python tax0b.py <out json> <n_boot> <unused> <capture dir> <ID run dir> [<ID run dir> ...]

Labeller: exactly TAX0's (10-way ridge on the change of future latents from the current frame, fitted on real futures
of ID successes at t < 48, lambda chosen out of fold), refitted on all training rows and applied to the capture.
GATE V1 (labeller reads other tasks' futures from this layout): real futures called their task in >= 0.8 of scenes,
both for the told task and for the other tasks.
READ ONLY IF V1 PASSES: the imagination under another task's instruction called that task (>= 0.7 -> the imagination
follows the instruction and TAX0's failure was something else; < 0.7 -> the imagination often keeps the scene's own
task); and how often it is called the scene's own task. If V1 fails for the other tasks: the labeller, not the
imagination, failed TAX0 (it reads task from layout-specific motion) and a different labeller is needed.
Intervals: Clopper-Pearson 95% over scenes.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

import wam_interp.experiments.traj as T

spec = importlib.util.spec_from_file_location("tax0", Path(__file__).with_name("tax0.py"))
t0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t0)


def fit(runs):
    data = {run: T.load_episodes(run) for run in runs}
    tasks = sorted({e["task"] for eps in data.values() for e in eps})
    rows = [r for run, eps in data.items() for r in t0.rows_of(run, eps, tasks, False) if r["success"]]
    x, y = np.stack([r["real"] for r in rows]), np.eye(len(tasks))[[r["task"] for r in rows]]
    eps = sorted({r["ep"] for r in rows})
    fold = np.array([eps.index(r["ep"]) % 5 for r in rows])
    best, _, _ = T.cross_fit(x, y, fold, {}, [lam * x.shape[1] for lam in t0.LAMS])
    predict = T.ridge(x, y)
    return lambda z: np.argmax(predict(z, best), 1), tasks


def rate(hits):
    k, n = int(np.sum(hits)), len(hits)
    return {"rate": k / n if n else None, "k": k, "n": n, "ci95": t0.clopper(k, n) if n else None}


def main():
    out, cap, runs = Path(sys.argv[1]), Path(sys.argv[4]), [Path(p) for p in sys.argv[5:]]
    label, tasks = fit(runs)
    real_own, real_other, img_own, img_other, img_other_as_own = [], [], [], [], []
    for f in sorted(Path(cap, "arrays").glob("*__capture.npz")):
        with np.load(f) as z:
            prompts = sorted({k.split("__")[0] for k in z.files if k.startswith("p")})
            own = int(z["p0__task"])
            for p in prompts:
                real, x0, task = z[f"{p}__real"], z[f"{p}__x0"], int(z[f"{p}__task"])
                cur = real[:, 0]
                r_hat = label(t0.chg(real[:, 1:], cur)[None])[0]
                i_hat = label(t0.chg(x0[:, 1:], cur)[None])[0]
                (real_own if p == "p0" else real_other).append(r_hat == task)
                (img_own if p == "p0" else img_other).append(i_hat == task)
                if p != "p0":
                    img_other_as_own.append(i_hat == own)
    gate = rate(real_own)["rate"] >= 0.8 and rate(real_other)["rate"] >= 0.8
    R = {"tasks": tasks, "gate_V1": {"real_told_task": rate(real_own), "real_other_tasks": rate(real_other),
                                     "passed": bool(gate)}}
    R["imagination"] = {"told_task_called_told": rate(img_own), "other_instruction_called_that_task": rate(img_other),
                        "other_instruction_called_scene_task": rate(img_other_as_own)}
    R["call"] = ("labeller fails on other tasks' futures (TAX0 failure is the labeller)" if not gate else
                 "imagination follows the other instruction" if rate(img_other)["rate"] >= 0.7 else
                 "imagination often keeps the scene's own task")
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
