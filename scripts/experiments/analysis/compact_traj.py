"""Compact copy of a --record run (used as COMPACT_HOOK by fasterwam_kv.sbatch, inside the job's venv).

    python compact_traj.py <results dir in scratch> <destination in home>

Copies every file except traj/ep*.npz (the latents) and futures/*.npz (captured future frames), then, for --record
runs, adds:
  readouts.npz  traj.analyze output (probe readouts, actuals, baselines, task / step / fold / episode per chunk)
  episodes.npz  per episode: eef, grip, replan steps t, decoded commands cmd (keys <task>__<ep>__<field>, or
                <task>__<condition>__<ep>__<field> when a task has several recorded conditions)
That is what the CPU correspondence analyses read; a few MB instead of ~0.5-1 GB. The probe is fitted here, once.
"""
import shutil
import sys
from pathlib import Path

import numpy as np

import wam_interp.experiments.traj as T

LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    big = 0
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        if (p.parent.name == "traj" and p.name.startswith("ep") and p.suffix == ".npz") or \
                (p.parent.name == "futures" and p.suffix == ".npz"):    # latents / captured future frames
            big += p.stat().st_size
            continue
        q = dst / p.relative_to(src)
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
    eps = T.load_episodes(src)
    if not eps:                                         # a future sweep: arrays/ and rows already copied
        print(f"compact: no recorded episodes; skipped {big / 1e6:.0f} MB of future frames; copy in {dst}", flush=True)
        return
    if len({e["id"] for e in eps}) < len(eps):          # several conditions per task (e.g. |move=): <task>/<cond>/<ep>
        for e, p in zip(eps, sorted(src.rglob("traj/ep*.npz"))):   # load_episodes' order
            e["id"] = f"{p.parents[2].name}/{p.parents[1].name}/{p.stem}"
    res = T.analyze(eps, n_folds=5, lams_rel=LAMS)
    arrays = {k: np.asarray(v) for k, v in res.items() if isinstance(v, (np.ndarray, list, tuple)) and k != "episodes"}
    np.savez_compressed(dst / "readouts.npz", episodes=np.asarray(res["episodes"]), **arrays)
    small = {f"{e['id'].replace('/', '__')}__{k}": e[k] for e in eps for k in ("eef", "grip", "t", "cmd")}
    np.savez_compressed(dst / "episodes.npz", **small)
    kept = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    print(f"compact: {len(eps)} episodes, {len(res['t'])} chunks; skipped {big / 1e6:.0f} MB of latents, "
          f"kept {kept / 1e6:.1f} MB in {dst}", flush=True)


if __name__ == "__main__":
    main()
