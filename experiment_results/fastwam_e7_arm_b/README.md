# E7 arm B, scripted motion pilot, results 12-08 18:10 KST

Setup as in PROTOCOL.md: Fast-WAM Optional IDM, sets F (11 variants it solved in at most 1 of seeds 42 to 51)
and S (11 it solved under every seed 42 to 46), seeds 52 and 53, arms native, correct (the task's first object O)
and wrong (an unused object W), 132 episodes. All ran from 6c3a97e (feat/e7-arm-b-scripted, local), clean, one
runner script (sha256 e2842096). Lanes stopped at the user's request 12:47 to 15:57 KST; the two tasks running
then (correct, seed 53) were rerun from the start, and their partial output (runs_partial_1208/) is in no
analysis. Numbers from summary.json (analyze_scripted.py) and runs/outcomes.json (outcomes.py).

Checks: every report completed, from a clean checkout; each arm covers the same 44 episodes with the same scene
and episode seed; outcomes rows match the episode lengths. Over the 7,540 calls the observed latent frame is
unchanged (anchor error 0), and the check that both runs of a call generate the same future, which would have
stopped the run, never fired. Before the pilot, --future native reproduced the seed 42 normal runs of 142, 1545
and 290 bitwise, and the smoke (seed 59) passed.

## Primary: subgoal (O placed at any step)

| set | native | correct | wrong |
|---|---|---|---|
| F | 6/22 (0.13 to 0.48) | 13/22 (0.39 to 0.77) | 0/22 (0.00 to 0.15) |
| S | 21/22 (0.78 to 0.99) | 14/22 (0.43 to 0.80) | 0/22 (0.00 to 0.15) |

95% Wilson intervals in brackets. Against native on the same episodes:

| set, arm | rescue | break | McNemar p | variants higher / lower / equal | success difference over variants, 95% bootstrap | sign-flip p |
|---|---|---|---|---|---|---|
| F, correct | 9/16 | 2/6 | 0.065 | 6 / 1 / 4 | -0.05 to 0.64 | 0.17 |
| F, wrong | 0/16 | 6/6 | 0.031 | 0 / 4 / 7 | -0.50 to -0.05 | 0.125 |
| S, correct | 0/1 | 7/21 | 0.016 | 0 / 4 / 7 | -0.59 to -0.09 | 0.125 |
| S, wrong | 0/1 | 21/21 | 1e-6 | 0 / 11 / 0 | -1.00 to -0.86 | 0.001 |

With 11 variants, the sign-flip test cannot go below 0.125 when only 4 variants change, or 0.0625 with 5.

## Following

- W placed in the wrong arm: F 17/22 (0.57 to 0.90), S 18/22 (0.61 to 0.93). In native once (1550, seed 53,
  tomato sauce into the basket at step 358), in correct never.
- First object that comes along with the gripper: in the wrong arm W in 42 of 44 (F 20, S 22; the other 2 hold
  nothing) and O in none. In native O in 31 of 44 (F 12, S 19), otherwise the milk (6), alphabet soup (4), cream
  cheese (2) or the yellow and white mug (1). In correct O in 33 (F 18, S 15), the milk in 6, nothing in 5.
- O is placed in none of the 44 wrong-arm episodes.

## Secondary

- Full task success: F native 1/22, correct 7/22 (0.16 to 0.53; rescue 6/21, break 0/1, McNemar p = 0.031;
  variants 4 higher, 7 equal, bootstrap 0.05 to 0.50, sign-flip p = 0.125), wrong 0/22. S native 21/22, correct
  13/22 (0.39 to 0.77; break 8/21, p = 0.0078; variants 5 lower, 6 equal, bootstrap -0.64 to -0.14, sign-flip
  p = 0.0625), wrong 0/22 (break 21/21).
- Steps to the subgoal, warm-up included, median over episodes that reach it: F native 163.5, correct 179; S
  native 159, correct 166.
- Replaced calls: F correct 882 (median 25 per episode), wrong 685 (19.5); S correct 773 (17.5), wrong 660
  (17.5). The shown 32 steps place the object in 234, 172, 141 and 107 of them. The median shown progress toward
  the region is 0 in three of the four (5 mm in S wrong), so in at least half of those calls the 32 steps do not
  bring the object closer. Mean absolute difference between the inserted and the generated future latents:
  median 0.49 to 0.54 per arm and set.

## By task kind (chosen after seeing the results, descriptive)

| | F native | F correct | S native | S correct |
|---|---|---|---|---|
| basket tasks 0, 1, 7 (cans, boxes), 5 + 5 variants | 1/10 | 6/10 | 9/10 | 9/10 |
| plate tasks 4, 6 (mugs), 6 + 6 variants | 0/12 | 1/12 | 12/12 | 4/12 |

Full task success. In the basket tasks the one S failure under correct (174, seed 53) fails under native too.
In the plate tasks the subgoal goes 5/12 to 5/12 on F and 12/12 to 5/12 on S under correct, while the wrong arm
holds W first in all 24 plate episodes and places it in 17. Mugs are where the script's grasp is known to
differ from Fast-WAM's (PROTOCOL.md caveats: the rim away from the handle against next to it, the gripper
straight down against tilted 5 to 10 degrees). Whether that difference causes the plate breaks is not tested
here. In 4 of the 8 S plate episodes that fail under correct (1666 seed 53, 1670 seed 52, 1794 seeds 52 and 53)
no call shows the mug placed within its 32 steps.

## What this does and does not show

- The future decides which object the policy goes for: shown W, it takes W first in 42 of 44 episodes, places
  it in 35, and never places the task's object, so all 21 S successes are lost (significant over episodes and
  over variants).
- The correct future raises full task success on F from 1/22 to 7/22 and lowers it on S from 21/22 to 13/22.
  Both are significant over episodes; over variants the changes go one way (4 up on F, 5 down on S) but too few
  variants change for the sign-flip test. The fixed expectation that correct rescues F and leaves S alone holds
  for the first part only.
- The future is a simulator render of a scripted motion, so this shows what the future channel can do when
  given such a render, not what the video model would generate. 22 variants and 2 seeds show only large
  effects.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. runs/ and smoke/ keep
the rollouts (actions and simulator states of every episode), from which outcomes.py writes outcomes.json. The
output of the two tasks stopped on 12-08 (runs_partial_1208) is in no analysis and is not here. The checks in
check/ that read the normal runs' rollouts (first_place.py, policy_disturbance.py, policy_mug_grasp.py and
from_policy_states.py) ran with them locally; their results are the JSON files next to them. PROTOCOL.md was fixed
before the runs and is kept as it was, so its paths name the working folders: explore/e7_armB_scripted is
fastwam_e7_arm_b here, e7_rescue fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal,
fastwam_e7_seeds and fastwam_e7_rescue/normal. The code is scripts/e7_pick_place.py and scripts/e7_fastwam_scripted.py
at 6c3a97e (#41).
