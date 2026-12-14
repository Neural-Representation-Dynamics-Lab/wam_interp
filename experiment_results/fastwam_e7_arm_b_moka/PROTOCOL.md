# E7 arm B, moka pot (fixed 12-10 KST, before the first policy episode)

Mannes, 12-10 15:35 to 15:40 KST: agreed to the design sent at 12-10 KST (team_docs/E7_moka_design_to_mannes_1210.md),
after the mug grasp rerun (explore/e7_armB_mug). The prediction is written down before the first episode.

Question: in the moka pot variants Fast-WAM does the task's first step and then fails on the moka pot that comes
after it. If the future shows a scripted pick and place of that pot from the live state, with the pot grasped
where Fast-WAM grasps it, does the correct future leave Fast-WAM's successes alone (S), and does Fast-WAM follow it
to place the pot where it fails (F)?

## What Fast-WAM does (NOTES.md, check/, normal rollouts of seeds 42 to 51, no policy run)

- Task 2, "turn on the stove and put the moka pot on it": in all 94 successes the stove first (median step 112),
  then the pot on the cook region (median 280). Task 8, "put both moka pots on the stove": the stove is on from
  step 0; in all 41 successes moka_pot_2 first, then moka_pot_1.
- F: in 9 and 23 the stove is turned on in all 20 rollouts and both pads never touch the pot; in 1871 moka_pot_2
  is placed in all 10 and moka_pot_1 pinched in 2 and placed in 1. So all three fail after the first step.
- Grasp (first step both pads touch the pot, 124 of the 135 successes): a pad on the handle in 90; grip site in
  the pot's frame median (0.005, 0.046, 0.042) m (handle toward +y); fingers tilted a median 18 degrees from
  straight down (task 2 16, task 8 31).
- Task 8's second pot goes a median (0.05, 0.04) m from the cook region's centre (41 successes).

## Design

The generated future is kept until the task's first step holds in the live episode (task 2: the stove on; task 8:
moka_pot_2 on the cook region). From the first call at which it holds, the future is the render of the script's
next 32 steps from the live state, as in the pilot, until moka_pot_1 is in the cook region and let go; after that
the generated future is kept again. Calls before the first step carry the metadata "waiting".

Script (scripts/e7_pick_place.py, 9a02648 on feat/e7-arm-b-moka, on top of c9dfa5f; script sha256 65ea6287):
moka_pot_1 is grasped at the root of its handle, grip site (0, 0.046, 0.042) m in the pot's frame, hand pointing
straight down; the hand travels above the pot's own top; on task 8 the pot goes to the cook region's centre plus
(0.05, 0.04) m in the region's frame, on task 2 to the centre. Carrying and placing are otherwise as in the pilot.

## Sets (sets.json)

- F: every moka pot variant Fast-WAM solved in at most 1 of seeds 42 to 51: 9, 23 (task 2, Background Textures),
  1871 (task 8, Sensor Noise).
- S: every task 2 variant that passes the pilot's S rule (solved under all of seeds 42 to 46, any factor except
  Language Instructions): 15, 365, 381, 382, 734, 752, 1573, 1588, 1604, 1607, 2248, 2258, 2278. By factor Sensor
  Noise 4, Robot Initial States 3, Light Conditions 3, Camera Viewpoints 2, Background Textures 1. Task 8 has
  none (its best, 1870 and 2029, 4 of 5).

## Episodes

Seeds 56 and 57, not used as an episode seed anywhere in E7 before. Two arms from 9a02648, each on the 16 variants
and both seeds (32 episodes, 64 in all): native (the generated future kept) and correct (the scripted future in
the window above). No wrong arm: task 8 has no object the task does not use. Everything else as in the pilot:
model, protocol, the two runs of a replaced call, the stop rule.

Smoke on seed 59 (in no analysis): correct on 15 and 1871.

## Script check (before any policy episode, no model involved)

From Fast-WAM's own state at the first saved step where the first step holds in its normal rollout (seeds 42
and 43, all 16 variants; start 98 to 205 steps after the reset), the script alone places moka_pot_1 in 32 of 32
runs, 115 to 175 steps after the start, and no other object moves more than 9 mm (script_check/). It grasps the
pot with both pads on the handle's root geom (g11) in all 32, grip site (0.000, 0.046, 0.040 to 0.041) m in the
pot's frame, tilted at most 0.4 degrees, and the pot ends within 3.6 degrees of upright
(script_check/moka_grasp_seed*.json). Tuned on these runs: the first version carried the hand at the height that
clears the other objects and knocked the 13 cm pot over in 9 and 23; the hand now travels above the pot's own top.
Rerun from the commit (script_check_commit/): 32 of 32, every saved run bitwise the same. From the same commit the
pilot's basket script check (seed 52, 10 variants) and the mug rerun's plate script check (seed 54, 15
variants) repeat bitwise.

## Measures

Primary, S: full task success, correct against native on the same episodes, with the variant as the unit: per
variant the success difference over its two seeds, a bootstrap of the mean difference over the 13 variants
(10,000 draws) and the exact sign-flip test. Exact McNemar over the 26 episodes alongside.

Secondary: the subgoal (moka_pot_1 placed at any step) the same way; F per episode (6 per arm, described only);
in how many episodes the window opened and at which step; replaced calls per episode; the first pinch of
moka_pot_1 and whether a pad is on the handle, per arm; steps to success; per replaced call, how far the shown 32
steps bring the pot toward the stove. Next to them, Fast-WAM's normal runs on these variants (F 1, 0 and 1 of
10; S 5 of 5 each). Analysis: outcomes_moka.py (outcomes.json) and analyze_moka.py (summary.json).

## Prediction (Jiwon, before any policy episode)

Confirmed by Jiwon, 12-10 16:41 KST.

What would count:
- S left alone: correct is at most 2 of the 26 S episodes below native on full task success (mean variant
  difference at least -0.08).
- S lowered: correct is 3 or more episodes below native, with more variants down than up.
- Anything else is partial.

Prediction: S is left alone. Reasons: in the mug rerun a correct future that grasps where Fast-WAM grasps kept
18 of 18 S episodes, and in the pilot the basket tasks, grasped from above like Fast-WAM, stayed at native's 9 of
10; here the script takes the pot at the handle root, within 5 mm of Fast-WAM's median grip site. Against it: the
script's hand points straight down while Fast-WAM's tilts a median 16 degrees on task 2, and the script comes down
from above the pot's top, so a loss here would point at the approach rather than the grip point.

F (no size predicted, 6 episodes per arm): correct gets moka_pot_1 on the stove in more F episodes than native.

## Checks

- --future native from 9a02648 on the seed 42 episodes of 15 and 1871 reproduces the normal run bitwise
  (check_native.py of the pilot).
- Smoke (check_smoke.py): in each episode the calls are waiting until the first step holds, then replaced until
  the pot is placed, then neither, and the first replaced call comes at or after the step the first step first
  holds (outcomes.json).
- Every replaced call, as in the pilot: frame zero equals the observation, the future is inserted as given, the
  two runs of the call generate the same future.
- analyze_moka.py: both arms cover the same episodes with the same scene and seed, from one revision and script;
  in every correct episode the actions before its first replaced call equal native's bitwise.

## Caveats fixed in advance

- S is task 2 only, 13 variants and 2 seeds; with all 13 changing the same way the sign-flip test reaches 0.0002,
  with 5, 0.0625. Task 8 enters only through 1871 in F.
- F has 3 variants, so F is descriptive.
- The grip point is matched; the tilt, the approach from above and the 34 of Fast-WAM's 124 grasps that take
  only the wall stay different.
- An episode where the first step never holds gets no replacement and is the native episode.
- A variant's start does not depend on the seed, so the two seeds differ only in the policy's sampling and the
  sensor noise.
