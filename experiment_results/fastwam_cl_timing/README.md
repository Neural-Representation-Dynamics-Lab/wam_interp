# Does Fast-WAM IDM's success depend on when its future gets there?

**Fast-WAM Optional IDM · LIBERO-10, 10 tasks x initial states 0-4 · 50 starts (CL1: 49) · seeds 47 and 48 · 646 closed-loop episodes in the compared arms**

[numbers/](numbers/) · [figures.py](figures.py)

**What changes when the future runs ahead of the robot?** A future that reaches its end point in the first half of
the chunk and then holds ("early") lowers task success by about half. With the model's own future, re-timed, success
falls from 49/50 to 24/50 on seed 47 and from 50/50 to 23/50 on seed 48.

**Is any mistiming harmful?** No. The same path held first and played late costs little (44/50 and 43/50), and a
half-speed future costs little on seed 47 (47/50). Early against late, the comparison fixed in advance for seed 48,
is -0.40 [-0.68, -0.12] (24 starts late solves and early does not, 4 the reverse).

**Does a simulator-rendered future behave the same?** In the same direction, more strongly. With a rendered
successful rollout as the future (CL1), early timing gives 10/49 against 47/49, and the robot leaves the rollout's
path. About two thirds of that loss remains when the model's own future is re-timed instead (CL2).

![Re-timings](figures/setup_retiming.png)

Figure 1. The four re-timings of a 9-frame future (frames 0-8). Simulator frames of one normal first chunk stand in
for the model's imagined frames; the runs re-time the model's own decoded frames (CL2 onward) or a rendered rollout
(CL1) in the same way.

![Success by timing](figures/success_by_timing.png)

Figure 2. Task success per arm, k/n above each bar, 95% bootstrap intervals over the 10 tasks. Left: rendered
successful rollout as the future. Right: the model's own future, re-timed, replan 32, two seeds (slow: seed 47 only).

| Study | Future | Seed | Arm (replan) | Success | Against | Difference [95% CI] | Arm-only / reference-only starts, McNemar p |
|---|---|---|---|---|---|---|---|
| CL1 | rendered rollout | 47 | early (32) | 10/49 | normal 47/49 | -0.76 [-0.90, -0.55] | 0 / 37, 1.5e-11 |
| CL1 | rendered rollout | 47 | early (10) | 30/49 | normal 46/49 | -0.33 [-0.54, -0.13] | 2 / 18, 4.0e-4 |
| CL2 | own, re-timed | 47 | early (32) | 24/50 | normal 49/50 | -0.50 [-0.68, -0.30] | 0 / 25, 6.0e-8 |
| CL2 | own, re-timed | 47 | early (10) | 39/50 | normal 49/50 | -0.20 [-0.34, -0.08] | 1 / 11, 0.006 |
| CL3 | own, re-timed | 47 | late (32) | 44/50 | normal 49/50 | -0.10 [-0.28, 0.02] | 1 / 6, 0.125 |
| CL3 | own, re-timed | 47 | slow (32) | 47/50 | normal 49/50 | -0.04 [-0.12, 0.04] | 1 / 3, 0.625 |
| CL3R | own, re-timed | 48 | early (32) | 23/50 | late 43/50 | -0.40 [-0.68, -0.12] | 4 / 24, 1.8e-4 |
| CL3R | own, re-timed | 48 | early (32) | 23/50 | normal 50/50 | -0.54 [-0.76, -0.32] | 0 / 27, 1.5e-8 |
| CL3R | own, re-timed | 48 | late (32) | 43/50 | normal 50/50 | -0.14 [-0.30, 0.00] | 0 / 7, 0.016 |

Early against late on seed 47 was found after the data (3 / 23, p 8.8e-5) and then fixed in advance for seed 48.

## Setup

- Model: Fast-WAM Optional IDM, `libero_optional_idm_2cam224.pt` from
  [yuanty/fastwam @ 8eaceeb](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705)
  (sha256 26b4efff..., recorded in every run), IDM condition.
- Task protocol: LIBERO-10 original tasks under the LIBERO-Plus install, 30 warm-up steps, 32-action chunks, 700
  policy steps, 256 px cameras. Replan every 32 steps (whole chunk) or 10.
- Future pathway. The action expert conditions on future video latents. At every call we replaced them; latent 0 (the
  live observation) is kept.
  - CL1: the future is a successful rollout of the same start by the unedited model (seed 43). Its states at frame
    offsets 0, 4, ..., 32 (normal) or 0, 8, ..., 32 then held (early), from the source state nearest the live one, are
    rendered in a scene copy and VAE-encoded.
  - CL2, CL3, CL3R: the model's own generated future is decoded to 9 frames, frame 0 set to the live observation,
    re-timed (Figure 1) and VAE-encoded again. Normal timing carries the same decode and encode round trip.
- Pairing: every arm runs the same starts with the same episode seed per start.

## Measures

- Success: the LIBERO task success flag within 700 policy steps. Every failure in every arm ends at the 700-step limit.
- Difference: success(arm) - success(reference), mean over starts. 95% percentile interval from 10,000 bootstrap
  draws over the 10 tasks with their starts (seed 0). Labels use a smallest effect of interest of 0.10: lower if the
  interval is below -0.10, same if inside +-0.10, otherwise inconclusive.
- McNemar: exact two-sided test on discordant starts, a cross-check that ignores task clustering. Arm-only starts are
  rescues (the arm solves, the reference does not); reference-only starts are breaks.
- Pace: geometric mean ratio of policy steps on starts both arms solve.

## Render validity

- CL1 (rendered): normal-timing renders give 47/49, the same as the unedited model at replan 32 (47/49, no
  discordant starts). The render is of another rollout, not of the model's own plan, and it was not compared with the
  model's own future sent through the same path.
- CL2 onward (own future): the normal-timing round trip gives 49/50 against the unedited model's 48/50 (seed 47).

## Files

- `numbers/cl1.json`, `cl2.json`, `cl3.json`, `cl3r.json`: the frozen reader's output per study (success, contrasts,
  pace, McNemar, per-call descriptives).
- `numbers/cl_counts.json`: rescue and break counts per contrast, the unedited model's success on the CL2 starts,
  seed 47 early against late, and timeouts, computed from the per-episode reports.
- Code: `scripts/cl_timing.py` (runs) and `scripts/cl_read.py` (reader), with the bootstrap in `scripts/sem1_read.py`.
- Exact runner versions in `source/`, used as `scripts/cl_timing.py` on commit `base_revision.txt` with `source/e7_fastwam_normal.py`: `cl_timing_cl1.py` (CL1 arms), `cl_timing_cl1_native.py` (CL1 source and native runs), `cl_timing_cl2.py`, `cl_timing_cl3.py` (CL3, CL3R).

Limits: one model, one benchmark, 10 task clusters, so the bootstrap intervals may be optimistic. Late, early and
normal have two seeds; slow and replan 10 have one. The normal arms are near ceiling, so rescue rates cannot be
estimated. The public files are aggregate numbers; they cannot rerun the policy.
