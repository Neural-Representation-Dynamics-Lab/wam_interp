"""TAX0c post hoc (2026-11-25, after TAX0c's V1 gate failed; a lead, not a finding). Two readings of the failure:
(a) the labeller cannot read other tasks' futures from mid-episode states; (b) mid-episode the policy itself keeps its
current task when told another one, so the REAL future under the other instruction really shows the scene's task.

    python tax0c_post.py <out json> <n_boot> <unused> <capture t=0 dir> <capture mid dir> <ID run dir> [...]

1. TAX0's labeller (as tax0b.fit): how often real other-instruction futures are called the SCENE's task, at t = 0
   and mid-episode (b predicts high mid-episode).
2. Divergence between instructions from the same state, in latents (the t = 0 capture kept no chunk actions):
   ||real_other - real_told|| over the future frames of the real futures (what the robot actually did under each
   instruction), and the same for the native imagination x0; at t = 0 vs mid-episode, paired by scene; mid / start
   ratio with a 95% bootstrap over scenes (b predicts the real-future ratio well below 1).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("tax0b", Path(__file__).with_name("tax0b.py"))
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)
t0 = tb.t0


def labels(cap, label):
    called = []
    for f in sorted(Path(cap, "arrays").glob("*__capture.npz")):
        with np.load(f) as z:
            own = int(z["p0__task"])
            for p in sorted({k.split("__")[0] for k in z.files if k.startswith("p")} - {"p0"}):
                real = z[f"{p}__real"]
                called.append(int(label(t0.chg(real[:, 1:], real[:, 0])[None])[0]) == own)
    return tb.rate(called)


def divergence(cap, key):
    out = {}
    for f in sorted(Path(cap, "arrays").glob("*__capture.npz")):
        with np.load(f) as z:
            pick = (lambda a: a[:, 1:]) if key == "real" else (lambda a: a)   # real keeps the current frame first
            told = pick(z[f"p0__{key}"].astype(np.float64))
            others = sorted({k.split("__")[0] for k in z.files if k.startswith("p")} - {"p0"})
            out[f.name.split("__")[0]] = float(np.mean([np.linalg.norm(pick(z[f"{p}__{key}"].astype(np.float64)) - told)
                                                        for p in others]))
    return out


def main():
    out, nb = Path(sys.argv[1]), int(sys.argv[2])
    start, mid, runs = Path(sys.argv[4]), Path(sys.argv[5]), [Path(p) for p in sys.argv[6:]]
    label, _ = tb.fit(runs)
    R = {"real_other_called_scene_task": {"t0": labels(start, label), "mid": labels(mid, label)}}
    for key in ("real", "x0"):
        a, b = divergence(start, key), divergence(mid, key)
        scenes = sorted(set(a) & set(b))
        x, y = np.array([a[s] for s in scenes]), np.array([b[s] for s in scenes])
        rng = np.random.default_rng(0)
        bs = [y[i].mean() / x[i].mean() for i in (rng.integers(0, len(scenes), len(scenes)) for _ in range(nb))]
        R[f"divergence_{key}"] = {"t0_mean": float(x.mean()), "mid_mean": float(y.mean()), "scenes": len(scenes),
                                  "mid_over_t0": float(y.mean() / x.mean()),
                                  "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
