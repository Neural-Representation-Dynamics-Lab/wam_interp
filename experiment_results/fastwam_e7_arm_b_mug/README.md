# E7 arm B, mug grasp rerun, results 12-10 13:40 KST

Setup as in PROTOCOL.md (fixed before the first policy episode): Fast-WAM Optional IDM, plate variants of tasks 4
and 6, sets F (6 variants) and S (9), seeds 54 and 55, arms native, opposite (the correct future with the pilot's
grasp opposite the handle) and beside (the correct future with the grasp beside the handle), 90 episodes. native
and beside ran from c9dfa5f (feat/e7-arm-b-mug-grasp, local, script sha256 20cfb336), opposite from 6c3a97e (script
sha256 e2842096), all from clean checkouts. Ran 12-10 09:58 to 13:12 KST on two lanes, no task failed. Numbers from
summary.json (analyze_mug.py) and runs/<arm>/outcomes.json (outcomes.py).

Checks: before the runs, --future native from c9dfa5f reproduced the seed 42 normal runs of 564 and 1666 bitwise,
and the smoke (seed 59, in no analysis) passed: the first call replaced and none after the first kept one, and at
264's first call the replacement differs from the pilot's under the opposite grasp. Every report completed; the three
arms cover the same 30 episodes with the same scene and episode seed; outcomes rows match the episode lengths;
native and beside share revision and script, opposite has the pilot's. Over the 2,069 replaced calls (opposite
1,313, beside 756) the observed latent frame is unchanged (anchor error 0), and the check that both runs of a call
generate the same future, which would have stopped the run, never fired.

## Primary: plate S, subgoal (white mug placed at any step)

| arm | S subgoal | pilot, seeds 52 and 53 (6 of these variants) |
|---|---|---|
| native | 18/18 (0.82 to 1.00) | 12/12 |
| opposite | 9/18 (0.29 to 0.71) | correct arm 5/12 |
| beside | 18/18 (0.82 to 1.00) | |

95% Wilson intervals in brackets. On the same episodes:

| comparison | higher / lower (episodes) | McNemar p | variants higher / lower / equal | mean difference over variants, 95% bootstrap | sign-flip p |
|---|---|---|---|---|---|
| beside against native | 0 / 0 | 1.0 | 0 / 0 / 9 | 0.00 to 0.00 | 1.0 |
| opposite against native | 0 / 9 | 0.0039 | 0 / 5 / 4 | -0.78 to -0.17 | 0.0625 |
| beside against opposite | 9 / 0 | 0.0039 | 5 / 0 / 4 | 0.17 to 0.78 | 0.0625 |

With 5 of 9 variants changing, the sign-flip test cannot go below 0.0625.

Prediction (PROTOCOL.md, before any policy episode), point by point:
- beside at most 2 of the 18 S episodes below native on the subgoal: 0. Mean variant difference at least -0.11: 0.
- more S variants up than down from opposite to beside: 5 up, 0 down.
- opposite lowers S again, below native in more variants than above: 5 below, 0 above.

All three hold, so by the protocol's terms S recovers.

Per variant (subgoal, seed 54 then 55; 1 = placed):

| S variant | factor | native | opposite | beside | pilot correct, seeds 52, 53 |
|---|---|---|---|---|---|
| 1666 | Sensor Noise | 11 | 00 | 11 | 00 |
| 1670 | Sensor Noise | 11 | 11 | 11 | 01 |
| 1692 | Sensor Noise | 11 | 00 | 11 | not in pilot |
| 2141 | Objects Layout | 11 | 11 | 11 | not in pilot |
| 2154 | Objects Layout | 11 | 11 | 11 | not in pilot |
| 564 | Robot Initial States | 11 | 00 | 11 | 00 |
| 1766 | Sensor Noise | 11 | 01 | 11 | 11 |
| 1794 | Sensor Noise | 11 | 00 | 11 | 00 |
| 2171 | Objects Layout | 11 | 11 | 11 | 11 |

Under the opposite grasp, 1666, 564 and 1794 lost both seeds in the pilot and again now.

## Secondary

Full task success on S equals the subgoal in every episode: native 18/18, opposite 9/18, beside 18/18 (pilot,
6 variants: native 12/12, correct 4/12).

Plate F (no size predicted; the prediction was beside at least as often as opposite on the subgoal):

| arm | F subgoal | F task | pilot subgoal, task |
|---|---|---|---|
| native | 5/12 (0.19 to 0.68) | 0/12 | 5/12, 0/12 |
| opposite | 7/12 (0.32 to 0.81) | 1/12 | correct 5/12, 1/12 |
| beside | 10/12 (0.55 to 0.95) | 1/12 | |

On the F subgoal, beside against native: 5 of 7 native failures rescued, 0 of 5 successes broken, McNemar p =
0.0625, variants 3 higher, 0 lower, 3 equal, bootstrap 0.08 to 0.75, sign-flip p = 0.25. Beside against opposite:
3 higher, 0 lower episodes, p = 0.25. On full task success F stays at 0 or 1 of 12 in every arm. With 6 variants
this is descriptive.

| F variant | factor | subgoal native / opposite / beside | task native / opposite / beside |
|---|---|---|---|
| 232 | Background Textures | 00 / 00 / 00 | 00 / 00 / 00 |
| 1685 | Sensor Noise | 00 / 00 / 11 | 00 / 00 / 10 |
| 264 | Background Textures | 01 / 11 / 11 | 00 / 00 / 00 |
| 271 | Background Textures | 11 / 01 / 11 | 00 / 00 / 00 |
| 923 | Camera Viewpoints | 11 / 11 / 11 | 00 / 01 / 00 |
| 1767 | Sensor Noise | 00 / 11 / 11 | 00 / 00 / 00 |

First object held: S native O in 18, opposite O in 16 and nothing in 2 (1692, both seeds), beside O in 18; F
native O in 10 and another object in 2, opposite and beside O in 12.

Median step of the subgoal, warm-up included (episodes that reach it): S native 140, opposite 189, beside 212.5; F native 170,
opposite 210, beside 216.5. Replaced calls per episode, median: S opposite 49, beside 18.5; F opposite 45.5, beside
19.5. Calls whose shown 32 steps end with the mug placed: S opposite 222 of 788, beside 106 of 369; F opposite 194
of 525, beside 135 of 387.

## Reading

On the plate tasks' always-succeeding variants, the correct future with the grasp beside the handle left every
episode as native had it (18/18), while the pilot's grasp, on the same episodes, again lost half of them (9/18,
including both seeds of the three variants that lost both in the pilot). So the pilot's plate S drop follows the grasp the
future shows, not the scripted future as such. The two grasps differ in side (36 degrees from the handle against
opposite it), depth (3.1 against 1.9 cm below the top) and approach (the old rim grasp could come down beside a
taller neighbour and slide in), and the rerun does not say which of these matters. On F the beside grasp places
the mug more often than native (10 against 5 of 12), but the second half of these tasks still fails, so full
task success does not move. Beside reaches the subgoal later than native (median step 212.5 against 140 on S).

## Caveats

- 9 S variants and 2 seeds; 5 variants carry the opposite and beside differences, so the variant level tests stop
  at 0.0625.
- The grasp is matched in side and depth only; the approach, the tilt and Fast-WAM's handle grasps (30% of its
  grasps) stay different.
- The basket and plate split that motivated this rerun was chosen after the pilot's results; this rerun covers
  plate tasks only and says nothing new about the basket tasks or the wrong arm.
- The future is a simulator render, so this shows what the future channel does with one, not what the video
  model would generate.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. runs/ and smoke/ keep
the rollouts (actions and simulator states of every episode), from which outcomes.py of ../fastwam_e7_arm_b writes
outcomes.json. script_check/, script_check_commit/ and script_check_old/ are the script checks of PROTOCOL.md, and
tuning/ the two runs the grasp was tuned on before any policy episode. PROTOCOL.md was fixed before the runs and is
kept as it was, so its paths name the working folders: explore/e7_armB_scripted is ../fastwam_e7_arm_b here and
e7_armB_mug this folder. The code is scripts/e7_pick_place.py at c9dfa5f (feat/e7-arm-b-mug-grasp, on top of
6c3a97e of #41); opposite ran from 6c3a97e.
