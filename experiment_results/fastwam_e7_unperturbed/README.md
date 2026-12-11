# E7 arm B, unperturbed render, results 11-29 19:50 KST

Setup and measures as in PROTOCOL.md, fixed before any arm B episode. All arm B runs from 9d3abd9
(feat/e7-arm-b), clean, every report complete, each ran the unperturbed future at offset 0. Arm A is the
4e747d9 rerun (fastwam_e7_checks/eval, identical to the first run), normal the 741d086 run
(fastwam_e7_rescue/normal). Numbers from summary.json (analyze_armB.py). Action differences are the mean absolute
difference between the executed and the normal chunk over the 10 executed steps, in the model's action space.

Checks: --future native reproduced the normal run bitwise on the three seed 42 episodes (207, 721, 1652). The
reset check passed in every episode, and every first source-episode call is at distance 0. In the seed 52 smoke
the first-call latent difference was 0.668 under arm B and 0.362 under arm A for variant 10, 0.3624 and 0.3643
for 1652. The three arms cover the same 125 evaluation episodes with the same scene and seed.

The reset check compares arm and object positions only. The placement of the fixed bodies, which LIBERO samples
at reset outside the simulator state, was compared afterwards (12-07, check/placement.json): the variant and the
unperturbed scene place them identically in all 125 evaluation episodes. The placement changes with the seed in
13 of the 25 variants, so the comparison could have failed.

## Evaluation episodes (25 variants x seeds 47 to 51)

| arm | successes | 95% Wilson |
|---|---|---|
| normal | 62/125 | 0.41 to 0.58 |
| arm A (shifted source future) | 52/125 | 0.33 to 0.50 |
| arm B (same source states, unperturbed render) | 54/125 | 0.35 to 0.52 |

Arm B against arm A: 17 episodes succeed only under B, 15 only under A, exact McNemar p = 0.86. With the variant
as the unit, B is higher in 5 variants, lower in 6 and equal in 14, sign-flip p = 0.92, and the bootstrap
interval of the success difference is -0.128 to 0.160.

Arm B against normal: rescue 21/63 (0.23 to 0.46), break 29/62 (0.35 to 0.59), McNemar p = 0.32; by variant
8 higher, 9 lower, 8 equal, sign-flip p = 0.53, difference interval -0.232 to 0.104. For comparison arm A on the
same episodes: rescue 24/63, break 34/62, p = 0.24.

So on these variants, rendering the source future without the shift made no detectable difference: arm B and
arm A succeed about equally often, both below normal but not significantly. The variant-level interval of the
B minus A difference, -13 to +16 points, is the precision of that statement.

By factor, descriptive:

| factor | episodes | normal | arm A | arm B | only B / only A | McNemar p |
|---|---|---|---|---|---|---|
| Background Textures | 50 | 24 | 18 | 25 | 13 / 6 | 0.17 |
| Light Conditions | 50 | 30 | 29 | 24 | 1 / 6 | 0.13 |
| Sensor Noise | 25 | 8 | 5 | 5 | 3 / 3 | 1.00 |

The Light Conditions gap comes almost entirely from one variant, 2459 (arm B 1/5, arm A 5/5). In Background
Textures arm B is higher in 58, 67, 207 and 230 (by 2 to 4 of 5), lower in 216 (1/5 against 5/5) and by one in
10 and 75. Per-variant counts are below.

## Source episodes (25, one per variant, each on its source seed)

| condition | successes | 95% Wilson |
|---|---|---|
| arm A (rollout) | 8/25 | 0.17 to 0.52 |
| arm B (unperturbed) | 12/25 | 0.30 to 0.67 |
| roundtrip | 14/25 | 0.37 to 0.73 |

Exact McNemar: against arm A, 6 only under B and 2 only under A, p = 0.29; against roundtrip, 2 only under B and
4 only under roundtrip, p = 0.69.

## Call level (evaluation episodes)

Spearman correlation between match distance and the executed difference, 95% interval from resampling variants
(10,000 draws), and the median executed difference by distance bin, calls per bin in brackets:

| arm | calls | Spearman | 95% interval | 0 to 1 cm | 1 to 2.4 cm | 2.4 to 5 cm | above 5 cm |
|---|---|---|---|---|---|---|---|
| arm B | 6,796 | 0.49 | 0.32 to 0.62 | 0.047 (1,046) | 0.066 (1,889) | 0.091 (2,029) | 0.138 (1,832) |
| arm A | 6,710 | 0.25 | 0.10 to 0.40 | 0.051 (1,395) | 0.070 (3,072) | 0.097 (1,363) | 0.089 (880) |

Up to 5 cm the two arms move the executed chunk by about the same amount at the same distance. Arm B has twice
as many calls above 5 cm, and moves the chunk more there (0.138 against 0.089). Distance is measured on the live
state, so this reflects where the arm B episodes went, not the rendering itself. The median latent difference
between the replacement and the generated future is 0.551 under arm B and 0.417 under arm A.

## Caveats

- As Mannes noted, an unperturbed render gives the action expert clean information about the scene, so this arm
  asks whether the future channel would suffice, not whether the video model would produce that future.
- Frame zero is the shifted observation and frames 1 to 8 are not, so the clip changes appearance after frame
  zero. That is the design of this arm, and it may itself cost something; these runs do not separate the two.
- 25 variants, one source each. The factor cells have 5 to 10 variants and are not tested against each other.
- Camera Viewpoints, Objects Layout and Robot Initial States (22 variants) are not in this arm; they need
  scripted motion.

## Per variant (successes of 5, seeds 47 to 51)

| variant | factor | normal | arm A | arm B |
|---|---|---|---|---|
| 10 | Background Textures | 1 | 4 | 3 |
| 26 | Background Textures | 2 | 0 | 0 |
| 58 | Background Textures | 3 | 0 | 3 |
| 67 | Background Textures | 2 | 0 | 2 |
| 75 | Background Textures | 1 | 3 | 2 |
| 78 | Background Textures | 2 | 0 | 0 |
| 160 | Background Textures | 2 | 5 | 5 |
| 207 | Background Textures | 4 | 1 | 5 |
| 216 | Background Textures | 4 | 5 | 1 |
| 230 | Background Textures | 3 | 0 | 4 |
| 2298 | Light Conditions | 2 | 4 | 3 |
| 2318 | Light Conditions | 5 | 5 | 5 |
| 2362 | Light Conditions | 5 | 5 | 5 |
| 2370 | Light Conditions | 1 | 5 | 5 |
| 2402 | Light Conditions | 5 | 0 | 0 |
| 2424 | Light Conditions | 5 | 5 | 5 |
| 2433 | Light Conditions | 1 | 0 | 0 |
| 2456 | Light Conditions | 3 | 0 | 0 |
| 2458 | Light Conditions | 2 | 0 | 0 |
| 2459 | Light Conditions | 1 | 5 | 1 |
| 1652 | Sensor Noise | 5 | 2 | 2 |
| 1682 | Sensor Noise | 3 | 0 | 0 |
| 1685 | Sensor Noise | 0 | 0 | 0 |
| 1870 | Sensor Noise | 0 | 1 | 3 |
| 1871 | Sensor Noise | 0 | 2 | 0 |

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; where the analysis compares rollouts, it ran with them and
the result is in summary.json. PROTOCOL.md was fixed before the runs and is kept as it was, so its paths name the
working folders: explore/e7_checks is fastwam_e7_checks here, e7_armB fastwam_e7_unperturbed, e7_branch
fastwam_e7_branch, e7_validity fastwam_e7_validity, e7_imagined fastwam_e7_imagined, e7_matched fastwam_e7_matched,
e7_firstframe fastwam_e7_first_frame, e7_lingbot lingbot_e7_validity, e7_longwam longwam_e7_validity, e7_rescue
fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal, fastwam_e7_seeds and fastwam_e7_rescue/normal.
feat/e7-arm-b, named here and in PROTOCOL.md, was a working branch and was not pushed; its commits are in #34.
