# E7 arm B, moka pot, results 12-10 19:43 KST

Setup as in PROTOCOL.md (fixed and prediction confirmed 12-10 16:41 KST, before the first policy episode): Fast-WAM
Optional IDM, sets F (9, 23 on task 2; 1871 on task 8) and S (13 task 2 variants), seeds 56 and 57, arms native and
correct, 64 episodes. Both arms ran from 9a02648 (feat/e7-arm-b-moka, local, script sha256 65ea6287) from a clean
checkout. Ran 12-10 16:51 to 19:38 KST on two lanes, no task failed. Numbers from summary.json (analyze_moka.py)
and runs/<arm>/outcomes.json (outcomes_moka.py).

Checks: before the runs, --future native from 9a02648 reproduced the seed 42 normal runs of 15 and 1871 bitwise
(the clip built from the first call after the first step, 17 of 25 and 28 of 45 calls), and the smoke (seed 59, in no
analysis) passed: in 15 and 1871 the calls wait until the first step holds (9 and 18 calls), are replaced from the
next call until the episode ends in success (14 and 27 calls), and the first replaced call is the first one at or
after the first step. Every report completed; both arms cover the same 32 episodes with the same scene and episode
seed; outcomes rows match the episode lengths. In every correct episode the actions before the first replaced call
equal native's bitwise. Over the 896 replaced calls the observed latent frame is unchanged (anchor error 0), and the
check that both runs of a call generate the same future, which would have stopped the run, never fired.

## Primary: S, full task success

| arm | S task success |
|---|---|
| native | 25/26 (0.81 to 0.99) |
| correct | 22/26 (0.66 to 0.94) |

95% Wilson intervals in brackets. Correct against native on the same episodes: 1 higher and 4 lower (McNemar
p = 0.375); variants 1 higher, 2 lower, 10 equal; mean difference over variants -0.12 (95% bootstrap -0.35 to 0.08);
sign-flip p = 0.5. The subgoal (moka_pot_1 on the stove at any step) equals task success in every episode.

Prediction (PROTOCOL.md, before any policy episode):
- S left alone, correct at most 2 of the 26 S episodes below native (mean variant difference at least -0.08): not
  met. Correct is 3 below native (4 lost, 1 gained), mean variant difference -0.12.
- By the rule fixed with it, this counts as S lowered: 3 or more below native, with more variants down (2) than up
  (1). The difference is not significant on either test and comes from two variants that lose both seeds.

| S variant | factor, level | native | correct |
|---|---|---|---|
| 15 | Background Textures, 2 | 11 | 11 |
| 365 | Robot Initial States, 2 | 11 | 11 |
| 381 | Robot Initial States, 2 | 11 | 11 |
| 382 | Robot Initial States, 2 | 11 | 11 |
| 734 | Camera Viewpoints, 4 | 11 | 00 |
| 752 | Camera Viewpoints, 2 | 11 | 11 |
| 1573 | Sensor Noise, 2 | 11 | 11 |
| 1588 | Sensor Noise, 2 | 10 | 11 |
| 1604 | Sensor Noise, 2 | 11 | 11 |
| 1607 | Sensor Noise, 4 | 11 | 00 |
| 2248 | Light Conditions, 4 | 11 | 11 |
| 2258 | Light Conditions, 4 | 11 | 11 |
| 2278 | Light Conditions, 4 | 11 | 11 |

Task success per seed (56, 57), 1 = success. In Fast-WAM's normal runs every S variant succeeded under all of
seeds 42 to 46.

## The four lost S episodes

In all four (734 and 1607, both seeds) the correct episode runs to the step limit and Fast-WAM never pinches the
pot, over 60 or 61 replaced calls. The script keeps showing the grasp: the shown 32 steps end with the pot grasped
in the scene copy in 151 of the 243 replaced calls (734: 55 of 60 and 54 of 61; 1607: 8 of 61 and 34 of 61), and
in none with the pot placed. In the 22 S episodes correct solves, 154 of 415 shown clips end with the pot grasped
and 82 with it placed. Where the hand is, at every 50th step (check/hand_path.py, gripper site against the script's
grip point at the handle root; after the runs, not a protocol measure):
- 734, both seeds: from step 200 to the step limit the hand stays 5.3 to 6.7 cm above the grip point and 1.7 to
  2.4 cm aside, with the gripper fully open (8.0 cm) and the pot upright. The script carries the hand over the pot
  8.6 cm above the grip point.
- 1607 seed 56: the hand comes down to 2.1 cm above the grip point at step 300 with the gripper open, and the pot
  tips, 34 degrees at step 300 and lying flat from step 400.
- 1607 seed 57: the hand stays 4.6 to 5.7 cm above the grip point from step 200 to 500, comes to 2.3 cm at step
  550, and the pot tips, 27 degrees at step 550 and flat from step 650.
- native on the same episodes: the hand reaches the grip point's height (within 0.6 cm), closes (opening 2.0 to
  2.6 cm at its closest) and the pot is on the stove by step 303 to 350.

The gained episode, 1588 seed 57: native runs to the step limit without a pinch, correct pinches at the handle at
step 225 and succeeds at 276.

## F (described only, 6 episodes per arm)

| F variant | normal, seeds 42 to 51 | native, seeds 56 and 57 | correct |
|---|---|---|---|
| 9 (task 2) | 1/10 | 00 | 01 |
| 23 (task 2) | 0/10 | 00 | 11 |
| 1871 (task 8) | 1/10 | 00 | 10 |

Correct 4/6 against native 0/6 (4 rescued, none broken; McNemar p = 0.125, sign-flip p = 0.25 over the 3 variants).
The prediction, correct gets the pot on the stove in more F episodes than native, held. Of the two correct F
failures, 9 seed 56 has the hand at the grip point's height, 1.9 to 2.1 cm aside with the gripper open, at steps
300, 450 and 600 and back above the pot in between, with no pinch; 1871 seed 57 pinches the pot at step 379 and
ends at the step limit with it 16.7 cm above its start.

## Secondary

- The window opened in all 32 correct episodes, and the first step was reached in all 64. Median call at which it
  opened: S step 120, F step 165 (warm-up included).
- Replaced calls per episode, median: S 17, F 38. Shown 32 steps that reach the pot placed: S 82 of 658, F 15 of
  238.
- First pinch of moka_pot_1: S native 24 of 26, all with a pad on the handle; correct 22 of 26, 19 on the handle.
  F native 0 of 6; correct 4 of 6, 1 on the handle.
- Steps to success, median over successes: S native 282, correct 284.5; F correct 539.5.

## Reading

- The prediction for S failed: the correct future lowered S by 3 episodes net, all from 734 and 1607, which lose
  both seeds, while the other 11 variants keep every episode. Neither test is significant, so this is a loss in two
  variants rather than a general drop.
- In the lost episodes the future kept showing the pot grasped, and Fast-WAM did not follow it down: it held the
  hand open above the pot (734) or came down and knocked the pot over (1607), where native pinches the pot at the
  handle 141 to 153 steps after the stove is on. The protocol said a loss would point at the approach rather than
  the grip point; the hover above the pot fits that, but no arm here separates the straight descent from the tilt.
- On F the correct future got the pot on the stove in 4 of 6 episodes where native failed all 6, in all three
  variants, including the two task 2 variants where Fast-WAM never pinched the pot in its 20 normal runs.

## Caveats

- 13 S variants on one task and 2 seeds; the losses sit in 2 variants, so the variant tests stop at p = 0.5.
- F has 3 variants and is descriptive.
- The two lost variants are both difficulty level 4 (Camera Viewpoints and Sensor Noise); 3 of the 11 others are
  level 4 too (2248, 2258, 2278, all Light Conditions).
- The hand path measure and the count of shown grasps were added after seeing the results.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. runs/, smoke/ and
native_check/ keep the rollouts (actions and simulator states of every episode), from which outcomes_moka.py writes
outcomes.json. script_check/ and script_check_commit/ are the script checks of PROTOCOL.md, tuning/ the run the
hand's travel height was fixed on before any policy episode, and regress_commit/ the basket and plate script checks
repeated from 9a02648. check/ holds the probes behind NOTES.md and, added after the runs, hand_path.py. PROTOCOL.md
and NOTES.md are kept as they were, so their paths and those in check/ name the working folders:
explore/e7_armB_moka is this folder, e7_armB_scripted is ../fastwam_e7_arm_b, e7_armB_mug is ../fastwam_e7_arm_b_mug,
and the normal runs of explore/e7_fastwam are ../fastwam_e7_seeds (seeds 42 to 46) and ../fastwam_e7_rescue/normal
(47 to 51). The code is scripts/e7_pick_place.py and scripts/e7_fastwam_scripted.py at 9a02648
(feat/e7-arm-b-moka, on top of c9dfa5f).
