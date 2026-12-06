"""Print one episode's EEF ADE / FDE and nulls step by step, so a person can recompute them by hand (V9).

  python -m corr2.explain --episodes DIR --out DIR --stem STEM

Pixels: x = column, y = row in the saved frame. Projection: p = R @ eef + t (world_to_cam), (u, v, w) = K @ p,
(x, y) = (u / w, v / w), then camera.flip. Error = Euclidean pixel distance; ADE = mean over the chunk's latent-end
frames, FDE = the last one. Episode value = mean over chunks c >= 1.
"""
import argparse
from pathlib import Path

import numpy as np

from . import traj
from .load import episode
from .run import load_measures


def explain(ep, ms, pool):
    np.set_printoptions(precision=4, suppress=True)
    print(f"episode {ep.stem}  task {ep.task}  success {ep.success}  camera {ep.cam['H']}x{ep.cam['W']} "
          f"flip {ep.cam['flip']}\nK =\n{np.asarray(ep.cam['K'])}\nworld_to_cam =\n{np.asarray(ep.cam['world_to_cam'])}")
    rows, chunks = traj.rows(ep, ms, pool), {}
    for i, c in enumerate(range(1, len(ep.t0))):
        ts, truth, preds, match = traj.predictions(ep, ms, pool, c)
        t, tp = ep.t0[c], ep.t0[c - 1]
        print(f"\nchunk {c}: t0 {t}, previous t0 {tp}, eef(t0) {ep.eef[t]}, eef(prev) {ep.eef[tp]}, "
              f"cv velocity/step {(ep.eef[t] - ep.eef[tp]) / (t - tp)}, nearest state = {match[0]} step {match[1]}")
        print("step  eef_xyz  executed_px  " + "  ".join(f"{k}_px {k}_err" for k in preds))
        errs = {k: np.linalg.norm(p - truth, axis=1) for k, p in preds.items()}
        for j, s in enumerate(ts):
            print(f"{s:4d}  {ep.eef[s]}  {truth[j]}  " + "  ".join(f"{preds[k][j]} {errs[k][j]:.3f}" for k in preds))
        for k in preds:
            ade, fde = errs[k].mean(), errs[k][-1]
            if not np.allclose([ade, fde], rows[k][i]):
                raise AssertionError(f"chunk {c} {k}: printed ({ade}, {fde}) != analysis {rows[k][i]}")
            chunks.setdefault(k, []).append((ade, fde))
            print(f"  {k}: ADE {ade:.3f}  FDE {fde:.3f}")
    print("\nepisode means over chunks (the values the bootstrap uses):")
    for k, v in chunks.items():
        print(f"  {k}: ADE {np.mean([a for a, _ in v]):.3f}  FDE {np.mean([f for _, f in v]):.3f}")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stem", required=True)
    a = p.parse_args(argv)
    eps = [episode(f) for f in sorted(a.episodes.glob("*.npz"))]
    ep = next(e for e in eps if e.stem == a.stem)
    pool = [o for o in eps if o.suite == ep.suite and o.task == ep.task and o.stem != ep.stem]
    explain(ep, load_measures(a.out / "measures" / f"{ep.stem}.npz", ep), pool)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
