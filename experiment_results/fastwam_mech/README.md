# Why does an early-stopping future break Fast-WAM IDM's grasps?

**Fast-WAM Optional IDM · LIBERO-10, 10 tasks x initial states 0-4 · 50 starts per seed · seeds 48 and 49 · own future re-timed early (0, 2, 4, 6, 8, 8, 8, 8, 8)**

[numbers/](numbers/) · [figures.py](figures.py)

This follows [fastwam_cl_timing](../fastwam_cl_timing/README.md), where a future that reaches its end point in the
first half of each 32-step chunk and then holds ("early") lowered task success by about half.

**How do the early runs fail? (descriptive, after the fact)** Mostly by closing the gripper on nothing, again and
again. In failed early episodes 55% of gripper closes end with the fingers meeting on nothing (121/218 on seed 47,
126/231 on seed 48), against 17% of closes in normal successes (15/87), where some tasks close on nothing by design.
Every failure ends at the 700-step limit.

**Is it the arm or the gripper?** The arm. On one video per call, the early chunk's gripper commands with the normal
arm solve 48/50 (same as normal, -0.04 [-0.10, 0.00]); the early chunk's arm with the normal gripper solves 16/50
(-0.68 [-0.84, -0.54]). Normal solves 50/50 and the early chunk itself 23/50 (seed 48).

**Which half of the early chunk?** Both. Running only the moving half of each early chunk before the model looks
again lowers success by -0.36 [-0.53, -0.21] (63/100 against 99/100, seeds 48 and 49 pooled) and does not slow the
starts it solves. Also running the held half lowers it a further -0.21 [-0.31, -0.12] (42/100) and slows solved
starts (1.35x and 1.42x the steps on seeds 48 and 49).

![Empty grasp](figures/setup_empty_grasp.png)

Figure 1. One start (task 0, "put both the alphabet soup and the tomato sauce in the basket", initial state 4,
seed 48, replan 16). The normal run lifts its first object at step 99 and finishes at step 281 after two
closes. The early run (moving half only) has closed its fingers on nothing at step 172; it closes 20 times, 15 on
nothing, and runs out of time. Simulator agent-view frames, rotated 180 degrees.

![Success](figures/success_mech.png)

Figure 2. Task success with 95% bootstrap intervals over the 10 tasks. Left: arm and gripper commands from different
timings of the same video (seed 48). Right: replanning every 16 steps runs only the moving half of each early chunk;
seeds 48 and 49 pooled.

| Test | Arm | Success | Reference | Difference [95% CI] | Arm-only / reference-only starts, McNemar p |
|---|---|---|---|---|---|
| MECH1, seed 48 | early gripper, normal arm | 48/50 | normal 50/50 | -0.04 [-0.10, 0.00], same | 0 / 2, 0.5 |
| MECH1, seed 48 | early arm, normal gripper | 16/50 | normal 50/50 | -0.68 [-0.84, -0.54], lower | 0 / 34, 1.2e-10 |
| MECH1, seed 48 | early | 23/50 | normal 50/50 | -0.54 [-0.76, -0.32], lower | 0 / 27, 1.5e-8 |
| MECH3 + MECH3S, pooled | early, replan 16 | 63/100 | normal, replan 16, 99/100 | -0.36 [-0.53, -0.21], lower | 1 / 37, 2.8e-10 |
| MECH3 + MECH3S, pooled | early, replan 32 | 42/100 | early, replan 16, 63/100 | -0.21 [-0.31, -0.12]¹ | 7 / 28, 5.1e-4 |
| MECH3 + MECH3S, pooled | early, replan 32 | 42/100 | normal, replan 32, 99/100 | -0.57 [-0.76, -0.38], lower | 0 / 57, 1.4e-17 |

¹ No label: the reference arm's lower interval end (0.46) is below the 0.5 gate the per-seed reader applies.

## Setup

- Model, task protocol and pairing as in [fastwam_cl_timing](../fastwam_cl_timing/README.md): `libero_optional_idm_2cam224.pt`
  from [yuanty/fastwam @ 8eaceeb](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705),
  LIBERO-10 original tasks, 30 warm-up steps, 32-action chunks, 700 policy steps. The future is the model's own
  generated video, decoded, frame 0 set to the live view, re-timed and VAE-encoded again.
- Arm or gripper (MECH1): at each call the model's video is re-timed both ways and the action expert runs on each, with
  the same noise seed. The robot runs the arm dimensions (0-5) of one chunk and the gripper dimension (6) of the
  other. Replan 32.
- Which half (MECH3, seed 48; MECH3S, seed 49): replan 16 runs the first 16 actions of each chunk, then the model looks
  again, so only the moving half of an early chunk ever runs. Normal at replan 16 controls for looking again more
  often. Replan 32 runs both halves.
- Grasp misses: a close is the gripper command turning from open to closed after warm-up; it misses when the finger
  gap is below 1 cm 15 steps later.

## Files

- `numbers/mech1.json`, `mech3.json`, `mech3s.json`: the frozen reader's output (success, contrasts, pace, McNemar).
- `numbers/mech3_pool.json`: seeds 48 and 49 pooled (100 seed x start units; bootstrap over the 10 tasks with both
  seeds' starts; pooled McNemar is a cross-check that ignores clustering).
- `numbers/mech0.json`, `mech1_grasp.json`, `mech3_grasp.json`, `mech3s_grasp.json`: grasp counts per arm.
- `numbers/mech_counts.json`: rescue and break counts and timeouts. `mech_checks.json`: first chunks of each arm
  against its reference runs. `example_episode_gap.json`: the finger-gap trace of the Figure 1 start.
- Code: `scripts/cl_timing.py` (runs, `--grip-timing`, `--replan-steps 16`), `scripts/cl_read.py` (`--mech`,
  `--mech3`), `scripts/cl_grasp.py` (grasp counts).
- Exact runner versions in `source/`, used as `scripts/cl_timing.py` as in `../fastwam_cl_timing`: `cl_timing_mech1.py` (MECH1), `cl_timing_mech2.py` (MECH2, MECH3, MECH3S); `cl_grasp.py` as run.

Limits: one model, one benchmark, 10 task clusters. MECH1 has one seed. The grasp analysis was defined after the
data. Swapping the arm and gripper breaks their coordination, and the swapped arm fails somewhat differently from the
early chunk itself (16/50 against 23/50; 3 / 10 discordant starts, p 0.09). The held-half contrast (replan 32 against 16) also halves how
often the model looks again, so it is not the held half alone. A splice of the two plans within a chunk moved the arm
off both plans, so it is not reported.
