# Fast-WAM rescue with a successful rollout's future (Roadmap E7)

When Fast-WAM Optional IDM fails an OOD variant, does it succeed if its generated future is replaced at every call by the future of a rollout that succeeded in the same variant? The future comes from the same shifted scene, so only its content changes (arm A in the E7 rescue plan).

`PROTOCOL.md` was written before any rescue episode, and its amendment (the match threshold) before any outcome was paired. Its paths refer to the working directory of the runs: `explore/e7_fastwam/eval` is `normal/` here.

Code:
- rollout: `scripts/e7_fastwam_rescue.py` at `16461da` (branch `feat/e7-rescue`), clean in every report.
- normal: `scripts/e7_fastwam_normal.py` at `741d086` (main merged into `feat/e7-future-content`, the runner is the same as at `b0ba9de`), clean in every report.

Model and protocol as in `../fastwam_e7_seeds`. Variants: the 49 that failed under some of seeds 42 to 46 and succeeded under others (`variants.txt`). Source: for each variant, the rollout of the lowest of those seeds that solved it (`sources.json`, files in `sources/`). Scored on seeds 47 to 51, which did not take part in choosing the variants or the sources: 245 paired episodes.

How the future is built: at every call the current simulator state is matched to the nearest source state after warm-up, by Euclidean distance over end effector position, gripper joint positions and object positions in metres. The source states 0, 4, ..., 32 steps after the match (clamped at its last state) are rendered in a second copy of the scene with the variant's sensor noise, and frame zero is the current observation. The clip's VAE latents replace the generated future latents 1 and 2 before the action expert reads them. The frame offsets follow Fast-WAM's data config (32 actions, 9 video frames, `action_video_freq_ratio` 4).

The rollout arm ran in two lanes: the 44 variants without sensor noise (`variants_plain.txt`) and the 5 Sensor Noise variants (`variants_noise.txt`), which take 9.6 s per call against 0.77 s because of the noise rendering. normal ran on 62 variants (`normal_variants.txt`): the 49 and the 13 that seeds 42 to 46 never solved.

Checks:
- `--future native` builds the same clips but keeps the generated future. On the seed 42 episodes of variants 207, 721 and 1652 (Background Textures, Camera Viewpoints, Sensor Noise) it reproduces the normal run bitwise in actions and simulator states (`check/native`, `compare_native.py`).
- In every episode the scene copy renders the reset state exactly as the live simulator, and the clip latents equal `encode_reference_video`'s. At every call clip frame zero equals the policy's input image, and the future the action expert reads equals the source latents. The script stops on any mismatch, and none happened. The observed latent frame is unchanged in every call.
- `analyze_rescue.py` checks that both arms completed from clean checkouts and cover the same 245 episodes with the same scene and episode seed, and that every rollout report used the files in `sources/` (sha256).

## Success

| | k/n | rate | 95% Wilson |
|---|---|---|---|
| normal success | 143/245 | 0.58 | 0.52 to 0.64 |
| rollout success | 118/245 | 0.48 | 0.42 to 0.54 |
| rescue (normal failures rollout solves) | 37/102 | 0.36 | 0.28 to 0.46 |
| break (normal successes rollout fails) | 62/143 | 0.43 | 0.36 to 0.52 |

Exact McNemar on the 37 against 62 discordant pairs: p = 0.015. With closest-state alignment, a successful rollout's future given at every call breaks more successes than it rescues failures.

By factor, descriptive:

| factor | normal | rollout | rescue | break | McNemar p | calls within 2.4 cm |
|---|---|---|---|---|---|---|
| Background Textures | 24/50 | 18/50 | 11/26 | 17/24 | 0.34 | 0.70 |
| Camera Viewpoints | 24/50 | 16/50 | 5/26 | 13/24 | 0.10 | 0.46 |
| Language Instructions | 9/10 | 5/10 | 0/1 | 4/9 | 0.125 | 0.54 |
| Light Conditions | 30/50 | 29/50 | 10/20 | 11/30 | 1.00 | 0.68 |
| Objects Layout | 14/20 | 16/20 | 5/6 | 3/14 | 0.73 | 0.85 |
| Robot Initial States | 34/40 | 29/40 | 3/6 | 8/34 | 0.23 | 0.68 |
| Sensor Noise | 8/25 | 5/25 | 3/17 | 6/8 | 0.51 | 0.59 |

The 13 variants that seeds 42 to 46 never solved succeed in 7 of their 65 normal episodes on seeds 47 to 51 (Camera Viewpoints 4/15, Background Textures 1/30, Sensor Noise 1/15, Robot Initial States 1/5). They are not part of the rescue.

## Coverage

Threshold 2.4 cm: the median distance a source rollout moves in one frame interval of the future (4 steps) in the match metric, pooled over the 49 sources after warm-up (16,966 states, quartiles 1.0 and 3.5 cm, p90 4.7 cm; `source_motion.json`). It uses no rescue or normal episode.

- Calls within it: 8,100 of 12,851 (0.63), by factor from 0.46 (Camera Viewpoints) to 0.85 (Objects Layout). Match distance over all calls: median 1.9 cm, p90 5.7 cm, largest 20.1 cm.
- Episodes whose calls all are within it: 50 of 245 (0.20 [0.16, 0.26]).
- On those 50: normal 40, rollout 44, rescue 8/10, break 4/40 (p = 0.39). The subset is selected on the rescue episode's own path, and an episode that drifts from its source both leaves the threshold and is more likely to fail, so this is not a test of the rescue.

## Future latent difference

Mean absolute difference between the source future latents and the generated ones, per call: median 0.41, p90 0.50. In the native check episodes the source is the same seed 42 episode, so the source future is that episode's real future; there the per-episode medians are 0.34 to 0.39.

## What this shows

- With closest-state alignment, a successful rollout's future at every call lowers success: 62 breaks against 37 rescues.
- It does not separate two causes: the future starting away from where the arm is or at another phase of the task (median 1.9 cm against 2.4 cm of median source motion per frame, p90 5.7 cm, no constraint on phase), and a rendered real future being harder for the action expert to use than its own generated one.

## Caveats

- One source rollout per variant and five evaluation seeds.
- No ID counterpart, since Fast-WAM solved every ID episode.

## Files

- `analyze_rescue.py` (standard library only, uses `wilson` and `mcnemar` from `../fasterwam_e7_pilot/analyze.py`) rewrites `summary.json`.
- `compare_native.py` (numpy) compares `check/native` with the seed 42 run in `../fastwam_e7_seeds` and the seed 42 rollouts in `sources/`.
- `source_motion.py` rewrites `source_motion.json`. It needs the LIBERO-Plus environment and `scripts/e7_fastwam_rescue.py`.
- `rollout/` and `normal/` hold the reports (10 and 5 files). The actions and simulator states of these episodes were recorded but are not included (136 MB).

One lane, from the repository root:

```
python scripts/e7_fastwam_rescue.py --future rollout --seed 47 \
    --task-ids $(cat experiment_results/fastwam_e7_rescue/variants_plain.txt) \
    --sources experiment_results/fastwam_e7_rescue/sources.json --output-dir results/e7_rescue \
    --checkpoint checkpoints/fastwam/libero_optional_idm_2cam224.pt \
    --dataset-stats checkpoints/fastwam/libero_optional_idm_2cam224_dataset_stats.json
```
