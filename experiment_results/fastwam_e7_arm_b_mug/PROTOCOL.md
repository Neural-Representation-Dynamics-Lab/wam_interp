# E7 arm B, mug grasp rerun (fixed 12-10 KST, before the first policy episode)

Mannes, 12-09 15:23 KST: rerun the plate tasks with the mug grasp closer to Fast-WAM's first, since whether S
recovers tells how to read all of arm B. Write down the prediction for plate S before running, use fresh seeds,
keep the pilot's numbers next to the rerun, treat the basket/plate split as exploratory, and use variants as the
unit for the stats since the seeds are clustered. Moka pot after that.

Question: in the pilot (explore/e7_armB_scripted), the correct future lowered full task success on the plate
tasks' always-succeeding variants from 12/12 to 4/12, and the script grasps the white mug differently from
Fast-WAM. If the script grasps it where Fast-WAM does, does the correct future leave those episodes alone?

## Fast-WAM's mug grasp against the script's

check/policy_mug_grasp.py and check/script_mug_grasp.py (in explore/e7_armB_scripted), no policy outcome
involved: the first step at which the white mug is grasped between the pads, in Fast-WAM's 150 successful normal
rollouts of tasks 4 and 6 (seeds 42 to 51), and in the script's seed 52 check runs of the 12 pilot plate variants.

| | Fast-WAM (150) | pilot script (12) |
|---|---|---|
| pads touch | wall 101, handle 45, both 4 | wall 12 |
| grip site from the handle, counterclockwise seen from above | wall grasps median 36° (quartiles 29° to 41°) | 179° |
| grip site below the top | median 3.1 cm (10th to 90th percentile 2.7 to 3.4) | 1.9 cm |
| closing direction against the radial direction | median 12° | 1° |
| tilt from straight down | median 3.1° (90th percentile 7.6°), leaning in no consistent direction | 0.1° |
| grip site 20 steps before the grasp | 4.4 cm above, 3.7 cm aside | 7.4 cm above, 0.3 cm aside |
| grip site 10 steps before the grasp | level, 1.0 cm aside | 0.2 cm above, 0.2 cm aside |

The pilot protocol put Fast-WAM's tilt at 5 to 10 degrees, from four rollouts; over the 150 it is a median 3.1.

Change (scripts/e7_pick_place.py, c9dfa5f on feat/e7-arm-b-mug-grasp, on top of 6c3a97e; script sha256 20cfb336):
the rim grasp goes to the point of the wall 36 degrees counterclockwise from the handle, the fingers closing across
the wall there, with the grip site 3.1 cm below the top (was: opposite the handle, 1.8 cm), and a rim grasp always
comes straight down onto the rim, never beside a taller neighbour to slide in (see the script check). The hand
still points straight down, the handle is never grasped, carrying and placing are as before, and boxes and cans are
grasped as before. The differences from Fast-WAM that remain are reported, not changed.

## Sets

Plate variants of tasks 4 and 6 only (sets.json).
- F: the pilot's 6 plate F variants, every plate variant Fast-WAM solved in at most 1 of seeds 42 to 51: 232, 1685
  (task 4); 264, 271, 923, 1767 (task 6). By factor Background Textures 3, Sensor Noise 2, Camera Viewpoints 1.
- S: the pilot's 6 plate S variants, 1666, 1670 (task 4) and 564, 1766, 1794, 2171 (task 6), and the 3 other plate
  variants that pass the pilot's S rule (solved under all of seeds 42 to 46, any factor except Language
  Instructions): 1692, 2141, 2154 (task 4). Since variants are the unit, S takes every plate variant the rule
  allows. By factor Sensor Noise 5, Objects Layout 3, Robot Initial States 1.

## Episodes

Seeds 54 and 55, used nowhere in E7 before. Three arms, each on the 15 variants and both seeds (30 episodes, 90
in all):
- native: the generated future kept, from c9dfa5f;
- opposite: the correct future with the pilot's grasp, run from the pilot's checkout (6c3a97e, script sha256
  e2842096), so it is the pilot's correct arm on new seeds;
- beside: the correct future with the grasp beside the handle, from c9dfa5f.

Everything else as in the pilot: the future, the stop rule, the model and protocol. The wrong arm is not rerun.
Smoke on seed 59 (in no analysis): beside on 264 and 1666.

## Script check (before any policy episode, no model involved)

As in the pilot, from every evaluation start for O and for W with the new script (seed 54; a variant's start does
not depend on the seed). Result, 12-09 KST (script_check/, logs/script_check_s54.log): all 30 runs pass. O is
placed 125 to 149 steps after the warm-up (median 136; the pilot's grasp, same 12 starts: 103 to 127), W 109 to
190 (median 149), and no other object moves more than 0.3 mm. The new script takes the white mug by the wall in
all 15, 36 to 39 degrees from the handle (median 38) and 3.1 to 3.2 cm below the top
(script_check/mug_grasp_seed54.json). The opposite grasp passed the pilot's check on the 12 pilot plate variants
and passes 6 of 6 on 1692, 2141 and 2154 (script_check_old/).

Tuned on these runs, before any policy episode (tuning/): the angle first came from all 150 grasps (29.5 degrees),
and became the wall grasps' 36 once the handle grasps were counted apart; and a rim grasp no longer comes down
beside a taller neighbour to slide in, which with the deeper grip had put a finger on the mug's rim in 2141 and on
its handle in 2171 (both failed). That change leaves the other 13 variants' runs bitwise as they were. Rerun from the commit c9dfa5f
(script_check_commit/): 30 of 30 pass, every saved run bitwise the same as above.

From states Fast-WAM reached (explore/e7_armB_scripted/check/from_policy_states.py with the new script, not a
pass criterion; check/from_policy_states.json): 118 calls, none with an error or a non-finite value, none moving
the mug more than 1 cm away from its plate. For O, 19 of 49 calls bring it more than 1 cm closer and 6 place it;
on the 12 pilot plate variants 18 of 43 and 3, the same counts as the pilot's grasp.

## Measures

Primary, plate S: the subgoal (the white mug placed at any step), beside against opposite and beside against
native on the same episodes, with the variant as the unit: per variant the success difference over its two
seeds, a bootstrap of the mean difference over the 9 variants (10,000 draws) and the exact sign-flip test.
Exact McNemar over episodes alongside. Opposite against native the same way.

Secondary: full task success the same way; plate F the same way; the first object held; steps to the subgoal;
per replaced call, how far the shown 32 steps bring the mug toward the plate.

Next to them, the pilot's native and correct arms on the same variants (seeds 52 and 53): S, the 6 piloted
variants, subgoal 12/12 and 5/12, task 12/12 and 4/12; F subgoal 5/12 and 5/12, task 0/12 and 1/12.
Analysis: analyze_mug.py, writes summary.json.

## Prediction (Jiwon, before any policy episode)

Confirmed by Jiwon, 12-10 KST.

What would count:
- S recovers: beside is at most 2 of the 18 S episodes below native on the subgoal (mean variant difference at
  least -0.11), and more S variants go up than down from opposite to beside.
- S does not recover: beside is within 0.11 of opposite (mean variant difference), so the losses come from
  something both grasps share (the straight descent, the pace, the rendered motion itself).
- Anything else is partial. If opposite does not lower S on the new seeds, the pilot's plate loss did not repeat
  and the rerun cannot tell the grasps apart.

Prediction: S recovers, and opposite again lowers S (below native in more variants than above). Reasons, both
from the pilot: where the script grasps like Fast-WAM (cans and boxes, from above across the body) the correct
future did not lower S (9/10 against 9/10 on the basket tasks); and Fast-WAM can follow a grasp opposite the handle
as such, since in the wrong arm it placed the red mug, grasped that way, in 17 of 24 plate episodes. So the
white-mug losses look like a conflict between the shown grasp and Fast-WAM's own habit for that mug. Against it:
in 4 of the 8 S plate losses no call showed the mug placed within its 32 steps, which the grasp change does not
address, so the recovery may be only partial.

F (no size predicted): beside reaches the subgoal at least as often as opposite.

## Checks

- --future native from c9dfa5f on the seed 42 episodes of 564 and 1666 reproduces the normal run
  bitwise (check_native.py of the pilot).
- Smoke (check_smoke.py): every call up to the subgoal replaced, none after; at 264's first call the replacement
  differs from the pilot's smoke under the opposite grasp, from the same state and seed.
- Every call, as in the pilot: frame zero equals the observation, the future is inserted as given, the two runs of
  the call generate the same future.
- analyze_mug.py: the arms cover the same episodes with the same scene and seed; native and beside ran from one
  revision and script, opposite from 6c3a97e and script e2842096.

## Caveats fixed in advance

- The basket and plate split that motivates this rerun was chosen after seeing the pilot's results, so it is
  exploratory; the rerun covers plate tasks only and says nothing new about basket tasks.
- 9 S variants and 2 seeds. With all 9 changing the same way the sign-flip test reaches 0.004; with only 5, 0.0625.
- The grasp is matched in side and depth only; the approach, the tilt and the 30% of Fast-WAM's grasps that take
  the handle stay different.
- A variant's start does not depend on the seed, so the two seeds differ only in the policy's sampling and the
  sensor noise.
