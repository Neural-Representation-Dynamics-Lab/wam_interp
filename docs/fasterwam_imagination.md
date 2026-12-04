# Faster-WAM imagined-future interventions

How Faster-WAM's action expert uses its imagined future on LIBERO-Goal (roadmap E1, E4, E6, E7). Released checkpoint `hustvl/FasterWAM@6bf9471`.

## Mechanism

In `infer_action_one_pass_future_cache`, one video-expert pass over [current frame latent, future latents] builds a K/V cache at the 8 condition layers (0, 4, ..., 28): 3 latent frames of 98 tokens. The action expert sees the future only through this cache, and the same cache is reused for every action denoising step. The released model runs this pass once, with pure-noise future latents.

An injection replaces the future latents with `(1 - sigma) * clean + sigma * noise` and runs the video pass at timestep `sigma` (`FutureRunner`, `src/experiments/fasterwam_future.py`). `clean` is a real, rendered or generated future. At `sigma = 1` the clean video has no effect, which is the native setting. Results at `sigma < 1` show what the action expert can read from the cache, not what it reads at deployment.

## Code

| Path | Role |
|---|---|
| `src/models/fasterwam/kv_cache.py` | Intercept and replace the fused future K/V cache: swaps, interpolation, scaling, averaging, re-timing, masks. Never edits model code or tensors in place. |
| `src/experiments/fasterwam_kv.py` | Open-loop K/V units and the closed-loop adapters (`ClosedLoopKVAdapter`, `FutureControlAdapter`, `SwitchingAdapter`) |
| `src/experiments/fasterwam_future.py` | `FutureRunner`: re-runs the cache pass with each input set separately (video seed, instruction, proprio, clean future at `sigma`, extra video denoising, attention masks) |
| `src/experiments/future_units.py` | Per-observation units for the future sweep |
| `src/experiments/traj.py` | `TrajRecorder` (imagined vs actual end-effector paths in closed loop) and its linear-probe analysis |
| `src/experiments/action_metrics.py`, `photometric.py` | Action-chunk deviation metrics; photometric camera shifts |
| `src/evaluations/LIBERO/appearance.py` | Render-only material and light edits |
| `src/evaluations/LIBERO/` | New `LiberoEvalConfig` fields `first_trial`, `rival_tasks` (also stop on another LIBERO-Goal task's goal) and `object_shift`; exact simulator snapshot and restore |
| `scripts/experiments/fasterwam_kv_sweep.py` | K/V experiments and closed-loop runs (`--record` saves trajectories) |
| `scripts/experiments/fasterwam_future_sweep.py` | Imagined-future experiments (`--experiment future heads axes content ...`) |
| `scripts/experiments/fasterwam_kv.sbatch` | Slurm job: builds the environment, runs the CPU tests, then a sweep |
| `scripts/experiments/plot_*.py` | Figures and tables from sweep outputs |
| `scripts/experiments/analysis/` | Analysis scripts named in each results README |

The `rot`, `rescue` and `objy` experiments and `object_shift` runs are for planned studies and have no results yet.

## Tests

```bash
pytest -q tests/test_fasterwam_kv.py tests/test_fasterwam_future.py tests/test_traj.py
```

CPU only, on a tiny randomly initialized Faster-WAM.
