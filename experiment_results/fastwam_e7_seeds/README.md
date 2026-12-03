# Fast-WAM Optional IDM normal over seeds 42 to 46 (Roadmap E7)

How much of Fast-WAM's OOD failure on the E7 variants is the variant and how much the seed, and which failures have a successful rollout in the same scene to serve as the correct future? This run picks the variants and the source rollouts for the rescue in `../fastwam_e7_rescue`.

Code: `scripts/e7_fastwam_normal.py` at `b0ba9de` (branch `feat/e7-future-content`), clean in every report. Protocol as in `../fastwam_e7_normal` with only `--seed` changed, on its 140 OOD variants, two report files of 70 per seed (`ood/normal`, 10 files). Each variant keeps its initial state, instruction, factor and level across seeds; the episode seed is seed + 1000003 x variant.

Every episode's actions and simulator states were recorded (700 files, 134 MB). They are not in this folder; the 49 used as rescue sources are in `../fastwam_e7_rescue/sources`.

Checks:
- The seed 42 rerun repeats the original seed 42 run in `../fastwam_e7_normal` in all 140 episodes (success, policy steps, inference calls, termination, episode seed and scene).
- All 175 failures ran to 700 policy steps.
- Across every pair of seeds, the reset state and the 30 warm-up actions are identical in all 140 variants, and the state at the end of warm-up differs by at most 7e-14, except in four Objects Layout variants of LIVING_ROOM_SCENE2 (2062, 2070, 2075, 2095) where it differs by 1.4e-3 to 2.4e-3. All four succeed under every seed (`warmup_check.json`).

## Success per seed

| seed | 42 | 43 | 44 | 45 | 46 | pooled |
|---|---|---|---|---|---|---|
| OOD | 108 | 105 | 111 | 100 | 101 | 525/700, 0.75 [0.72, 0.78] |

## Variants by the number of seeds that solved them

| seeds solved | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| variants | 13 | 11 | 7 | 14 | 17 | 78 |
| expected if every variant had the pooled rate 0.75 | 0.1 | 2.1 | 12.3 | 36.9 | 55.4 | 33.2 |

78 variants never fail and 13 never succeed, against 33 and 0.1 under one shared rate, so most of the outcome is fixed by the variant. 49 variants succeed under some seeds and fail under others.

Of the 32 seed 42 failures, 13 also fail under seeds 43 to 46, and 19 succeed under at least one of them (1 seed: 8, 2: 5, 3: 4, 4: 2). A rescue rate measured on the seed 42 failures under new seeds would count these as rescues without any intervention, which is why the rescue is scored on separate seeds.

## By factor

Successes over 5 seeds x 20 variants, and variants by seeds solved (0 to 5):

| factor | successes | per seed (42 to 46) | variants 0 / 1 / 2 / 3 / 4 / 5 |
|---|---|---|---|
| Background Textures | 41/100 [0.32, 0.51] | 9, 9, 10, 7, 6 | 6 / 4 / 3 / 1 / 2 / 4 |
| Camera Viewpoints | 59/100 [0.49, 0.68] | 13, 13, 12, 11, 10 | 3 / 3 / 2 / 3 / 2 / 7 |
| Language Instructions | 97/100 [0.92, 0.99] | 19, 19, 20, 19, 20 | 0 / 0 / 0 / 1 / 1 / 18 |
| Light Conditions | 80/100 [0.71, 0.87] | 15, 14, 18, 16, 17 | 0 / 2 / 0 / 4 / 4 / 10 |
| Objects Layout | 96/100 [0.90, 0.98] | 19, 20, 20, 17, 20 | 0 / 0 / 0 / 0 / 4 / 16 |
| Robot Initial States | 81/100 [0.72, 0.87] | 18, 15, 17, 16, 15 | 1 / 0 / 1 / 4 / 3 / 11 |
| Sensor Noise | 71/100 [0.61, 0.79] | 15, 15, 14, 14, 13 | 3 / 2 / 1 / 1 / 1 / 12 |

## Correct-future sources for the rescue

`failing.json` lists every variant that failed under at least one seed, with its failed seeds and the rollout files of the seeds that solved it.

- 62 variants fail at least once (175 failed episodes).
- 49 of them have a successful rollout of the same variant under another seed, covering 110 failed episodes: Background Textures 10, Camera Viewpoints 10, Light Conditions 10, Robot Initial States 8, Sensor Noise 5, Objects Layout 4, Language Instructions 2.
- 13 never succeed (65 failed episodes) and need another source: Background Textures 6, Camera Viewpoints 3, Sensor Noise 3, Robot Initial States 1. Ten are level 4. Seven come from two base tasks (LIVING_ROOM_SCENE6 white mug on the plate 4, LIVING_ROOM_SCENE2 cream cheese box and butter 3). Faster-WAM solved 2 of the 13 at seed 42 (722, 923).

## Caveats

- Five seeds per variant, so a 0/5 or 5/5 variant can still fail or succeed under other seeds.
- A source rollout shares the failed episode's scene and state up to the end of warm-up; the two separate from the first model call on.

## Files

- `analyze_seeds.py` (standard library only) checks completion, revision, scenes, episode seeds and the seed 42 rerun, and rewrites `summary.json` and `failing.json`.
- `check_warmup.py <rollouts dir>` (numpy) rewrites `warmup_check.json` from the recorded rollouts.
