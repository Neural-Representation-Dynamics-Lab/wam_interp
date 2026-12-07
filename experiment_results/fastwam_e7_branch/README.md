# E7 branching arm, results 11-30 08:50 KST

Setup and measures as in PROTOCOL.md, including its amendment of 11-29 20:46 KST (before any analysed episode).
All branching runs from 41513d1 (feat/e7-branch), clean, every report complete, each ran the branch future at
offset 0. Arm A is the 4e747d9 rerun (fastwam_e7_checks/eval), normal the 741d086 run (fastwam_e7_rescue/normal).
Numbers from summary.json (analyze_branch.py). Action differences are the mean absolute difference between the
executed and the normal chunk over the 10 executed steps, in the model's action space.

Checks: --future native reproduced the normal run bitwise on the three seed 42 episodes (207, 721, 1652). Smoke
passed: on variant 10's source seed the first call gave arm A's source index, frames, latent difference and chunk
difference exactly, with zero distance from the source path. On all 49 source episodes the first call is at
distance 0 and gives arm A's source index, frames, latent difference and chunk difference exactly. The per-frame
distance from the source path is 0 in 47 of them and at most 2.6e-16 m in two (seed 42 variant 782, seed 44
variant 445), within the copy check's residual. PROTOCOL.md asked for zero; the analysis records these two
instead of stopping (deviation). The three arms cover the same 245 evaluation episodes with the same scene and
seed.

## Evaluation episodes (49 variants x seeds 47 to 51)

| arm | successes | 95% Wilson |
|---|---|---|
| normal | 143/245 | 0.52 to 0.64 |
| arm A (nearest source state) | 118/245 | 0.42 to 0.54 |
| branching (source motion from the live state) | 117/245 | 0.42 to 0.54 |

Branching against arm A: 29 episodes succeed only under branching, 30 only under arm A, exact McNemar p = 1.0.
With the variant as the unit, branching is higher in 12 variants, lower in 11 and equal in 26, sign-flip
p = 1.0, and the bootstrap interval of the success difference is -0.110 to 0.098.

Branching against normal: rescue 39/102 (0.29 to 0.48), break 65/143 (0.38 to 0.54), McNemar p = 0.014; by
variant 13 higher, 23 lower, 13 equal, sign-flip p = 0.14, difference interval -0.241 to 0.024. Arm A on the same
episodes: rescue 37/102, break 62/143, p = 0.015.

So starting the source motion where the arm is made no detectable difference to arm A. Within this precision
(about -11 to +10 points), the distance between the arm and the start of the shown motion does not account for
what arm A does.

By factor, descriptive:

| factor | episodes | normal | arm A | branching | only branching / only A | McNemar p |
|---|---|---|---|---|---|---|
| Background Textures | 50 | 24 | 18 | 18 | 6 / 6 | 1.00 |
| Camera Viewpoints | 50 | 24 | 16 | 16 | 4 / 4 | 1.00 |
| Language Instructions | 10 | 9 | 5 | 7 | 5 / 3 | 0.73 |
| Light Conditions | 50 | 30 | 29 | 24 | 5 / 10 | 0.30 |
| Objects Layout | 20 | 14 | 16 | 15 | 3 / 4 | 1.00 |
| Robot Initial States | 40 | 34 | 29 | 32 | 4 / 1 | 0.38 |
| Sensor Noise | 25 | 8 | 5 | 5 | 2 / 2 | 1.00 |

Successful plan for the factors without a clean scene (Camera Viewpoints, Objects Layout, Robot Initial States,
22 variants, 110 episodes), as PROTOCOL.md labels it: normal 72, arm A 61, branching 63; against arm A p = 0.82;
against normal rescue 14/38, break 23/72, p = 0.19.

## Source episodes (49, one per variant, each on its source seed)

| condition | successes | 95% Wilson |
|---|---|---|
| arm A (rollout) | 19/49 | 0.26 to 0.53 |
| branching | 23/49 | 0.34 to 0.61 |
| roundtrip | 32/49 | 0.51 to 0.77 |

Exact McNemar: against arm A, 6 only under branching and 2 only under arm A, p = 0.29; against roundtrip, 2 only
under branching and 11 only under roundtrip, p = 0.023. Starting every future at the arm does not close the gap
to Fast-WAM's own future after the decode and encode path.

## Call level (evaluation episodes)

Spearman correlation between match distance and the executed difference, 95% interval from resampling variants
(10,000 draws), and the median executed difference by distance bin, calls per bin in brackets:

| arm | calls | Spearman | 95% interval | 0 to 1 cm | 1 to 2.4 cm | 2.4 to 5 cm | above 5 cm |
|---|---|---|---|---|---|---|---|
| branching | 13,239 | 0.48 | 0.37 to 0.57 | 0.037 (3,008) | 0.057 (4,035) | 0.095 (4,195) | 0.103 (2,001) |
| arm A | 12,851 | 0.46 | 0.34 to 0.56 | 0.038 (3,103) | 0.065 (4,997) | 0.090 (2,851) | 0.108 (1,900) |

The executed chunk moves away from the normal chunk with match distance by about the same amount in both arms,
although under branching the shown motion starts at the arm at every call. The branched future is, per call, at
most 2.7 cm (median; p90 9.6 cm) and at its last frame 2.3 cm (median) from the source state arm A would show.
The median latent difference between the replacement and the generated future is 0.405 under branching and 0.407
under arm A.

## What this does and does not show

- Neither removing the shift from the future (arm B, fastwam_e7_unperturbed) nor starting it at the arm
  (this arm) changes the outcome relative to arm A, and on the source episodes branching stays below roundtrip.
- Two differences from Fast-WAM's own future remain in every rendered arm: the frames are simulator renders, not
  the model's own decoded frames, and the motion is the source's plan, not the one the model would make. These
  runs do not separate the two.
- One source rollout per variant; the factor cells have 2 to 10 variants and are not tested against each other.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; where the analysis compares rollouts, it ran with them and
the result is in summary.json. PROTOCOL.md was fixed before the runs and is kept as it was, so its paths name the
working folders: explore/e7_checks is fastwam_e7_checks here, e7_armB fastwam_e7_unperturbed, e7_branch
fastwam_e7_branch, e7_validity fastwam_e7_validity, e7_imagined fastwam_e7_imagined, e7_matched fastwam_e7_matched,
e7_firstframe fastwam_e7_first_frame, e7_lingbot lingbot_e7_validity, e7_longwam longwam_e7_validity, e7_rescue
fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal, fastwam_e7_seeds and fastwam_e7_rescue/normal.
feat/e7-branch, named here and in PROTOCOL.md, was a working branch and was not pushed; its commits are in #34.
