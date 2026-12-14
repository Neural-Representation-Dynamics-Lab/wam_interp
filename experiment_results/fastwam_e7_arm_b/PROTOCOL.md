# E7 arm B, scripted motion (fixed 12-08 01:07 KST, before the first policy episode)

Mannes, 12-06 23:05 and 23:18 KST: a scripted-motion arm on episodes that fail under almost every seed, so seed
instability is out of the way, with an incorrect scripted future as the baseline (selectivity against
sensitivity). 12-07 14:57 and 15:00 KST: the two sets below agreed, the script left to us, start with the first
pick and place.

Question: if Fast-WAM's future is replaced at every call by a render of a scripted pick and place of the task's
object, started from the live state, does it rescue episodes that fail under almost every seed and leave alone
episodes that succeed under every seed? And does the same script aimed at an object the task does not use break
the episodes that succeed?

Model and protocol as in explore/e7_rescue/PROTOCOL.md: Fast-WAM Optional IDM, condition idm, 10 inference steps,
30 warm-up steps, horizon 32, replan 10, 256 px, 700 max policy steps.

## Sets

- F, 11 variants Fast-WAM solved in at most 1 of seeds 42 to 51 (explore/e7_fastwam seeds and eval): basket
  tasks 142 (task 7), 311 (task 0), 722, 1545, 1550 (task 1); plate tasks 232, 1685 (task 4), 264, 271, 923, 1767
  (task 6). By factor Background Textures 4, Sensor Noise 4, Camera Viewpoints 2, Robot Initial States 1.
- S, 11 variants of the same tasks it solved under all of seeds 42 to 46 (they were not run on 47 to 51), as many
  per task as F. Within a task F's factors come first, then any factor except Language Instructions, then the
  lowest id: 290 (task 0); 1553, 709, 174 (task 1); 1666, 1670 (task 4); 1766, 564, 1794, 2171 (task 6); 599
  (task 7). By factor Sensor Noise 5, Robot Initial States 3, Camera Viewpoints 1, Background Textures 1, Objects
  Layout 1.
- The 3 moka pot variants of the 14 (9 and 23, task 2; 1871, task 8) come later, once a script for their first
  subgoal passes the check below. Task 2's goal also needs the stove turned on, which is not a pick and place.

## Script

Objects (check/first_place.py and check/wrong.py, run 12-07 before anything else):
- The scripted object O of a task is the task object Fast-WAM grasps and places first in its own successful normal
  rollouts of the task, seeds 42 to 51 (337 rollouts). In every task it is the first object of the instruction.
- The wrong object W is an object the task does not use, of O's kind if the scene has one (cans, boxes, mugs),
  otherwise the unused object closest to O in bounding-box volume, ties by distance to O at reset.
- W goes to O's region (the basket's contain region, or the plate the task puts O on). Either counts as placed
  when the BDDL predicate of that object and region holds (In or On) and the object no longer comes along with
  the gripper (defined under Controller); the predicate alone also holds while an object is carried into the
  basket.

| task | F / S variants | O, first grasped and placed | W |
|---|---|---|---|
| 0, alphabet soup and tomato sauce in the basket | 311 / 290 | alphabet soup, 89 of 89 | ketchup (no unused can; 301 against 297 cm3) |
| 1, cream cheese and butter in the basket | 722, 1545, 1550 / 1553, 709, 174 | cream cheese, 83 of 83 | tomato sauce (no unused box; 292 against 62 cm3) |
| 4, white mug on the left plate, yellow and white mug on the right | 232, 1685 / 1666, 1670 | white mug, 95 of 95 | red mug, to the left plate |
| 6, white mug on the plate, pudding right of it | 264, 271, 923, 1767 / 1766, 564, 1794, 2171 | white mug, grasped first in 55 of 55, placed first in 52 | red mug |
| 7, alphabet soup and cream cheese in the basket | 142 / 599 | alphabet soup, 15 of 15 | tomato sauce |

In those rollouts the first object is in its region after a median of 130 to 193 steps (warm-up included).

Controller. Closed loop on the simulator state with OSC_POSE delta actions, gripper pointing down. The phase is
read from the state, so the script continues from wherever the arm is:
- the object is in its region: nothing left to show (stop rule below);
- the object comes along with the gripper, that is, it is grasped between the pads (robosuite _check_grasp) or
  touches the gripper and nothing else: carry it above the region at a fixed clearance, lower, open; an object
  that stays on the open gripper is lowered until it rests;
- another object comes along with the gripper: open and rise;
- otherwise: move above the object, turn to the grasp yaw, descend, close, lift.

Boxes are grasped across their short side and cans across the body. Mugs do not fit into the gripper's 7.8 cm
opening, so they are grasped by the rim: the fingers close across the wall along their current direction, on the
side away from the handle. Where an object stands under the hand at the grasp, the hand comes down beside it and
slides in at grasp height, as Fast-WAM does next to the milk in task 1. The largest position component of an
action is capped at 0.75 and the largest rotation component at 0.1, the medians over the same 337 rollouts of the
90th and the 99th percentile of Fast-WAM's own (its end effector moves a median 7.3 mm per step there), so the
shown motion keeps about the policy's pace. Code: scripts/e7_pick_place.py on feat/e7-arm-b-scripted.

Future (scripts/e7_fastwam_scripted.py). At every call the scene copy of the variant takes the live state (as
--future branch) and the script drives it for 32 steps. Frames 1 to 8 are its states at Fast-WAM's frame offsets,
rendered with the variant's appearance, camera and sensor noise, and frame zero is the live observation. The
correct and the wrong future take this same path and differ only in the object.

Stop rule. Once the scripted object is placed in the live episode, the remaining calls keep the generated
future, so the policy goes on with its own future and the script never shows a still arm.

## Script check (before any policy episode, no model involved)

From every evaluation start (variant and seed, after the 30 warm-up steps) the script runs alone in the live
simulator, rebuilt every 10 steps as in the closed loop, once for O and once for W (scripts/e7_pick_place.py run
as a program). A run passes if the object is placed within 400 steps and still placed 20 steps later, and no
other object has moved more than 2 cm. Fast-WAM itself stays within 2 cm up to its first placement in 90% of the
337 rollouts; the exception is the milk in task 1, which it moves further in 27 of 83
(check/policy_disturbance.json). The script may be tuned on these runs, since no policy outcome is involved. The
pilot starts only when every start passes for both objects. Pass rates and steps to completion are reported.

Result, 12-08 KST (script_check/, logs/script_check_s*.log). All 44 runs of seed 52 pass (22 variants, O and W).
O is placed 103 to 134 steps after the warm-up (median 112.5) and W 89 to 140 (median 114.5); in Fast-WAM's
rollouts the first object's predicate first holds after a median of 130 to 193 steps, warm-up included. No other
object moves more than 2.3 mm. A variant's simulator start does not depend on the seed (the states differ by
less than 1e-13; the seed changes the policy's sampling and the sensor noise), so seed 53 repeats seed 52 (44 of
44, placed at the same steps) and the check covers 22 starts. The smoke starts (seed 59, 264 and 1553) pass 4 of
4. Tuned on these runs: coming down beside a taller neighbour (the first version landed on the milk in 1545) and
the side it comes down on (599).

From states the policy reached (check/from_policy_states.py, added 12-08 before any policy episode; not a pass
criterion). The seed 42 normal rollout of each variant is replayed, and every 100 steps the script drives the
scene copy for 32 steps from the live state, as at a call of the runner, for O and for W until that object is
placed in the rollout: 200 calls, none with an error or a non-finite action, none moving the object more than
1 cm away from its region. For O, 23 of 86 calls bring it more than 1 cm closer and 4 place it; in the others the
32 steps only cover the approach. This check changed the script once: in 1767 Fast-WAM leaves the mug jammed
between its open fingers, which is no grasp between the pads, and the script went after a mug that moved with
its own hand. An object that touches the gripper and nothing else now counts as carried. With that change 34 of
the 44 runs above are bitwise the same as before and the other 10 place the object 1 to 4 steps earlier or later.

## Episodes

Arms: native (the clip is built and the generated future kept), correct (O) and wrong (W). Seeds 52 and 53, which
were not used to select the sets: 22 variants x 2 seeds x 3 arms = 132 episodes. Smoke on seed 59 (in no analysis):
264 (F, plate) and 1553 (S, basket, sensor noise) under correct and wrong.

## Measures

Primary:
- Subgoal success, O placed at any step of the episode. Per set, correct against native and wrong against
  native: successes with 95% Wilson intervals, exact McNemar over episodes, and with the variant as the unit, a
  bootstrap of the success difference over the 11 variants (10,000 draws) and the exact sign-flip test
  (analyze_scripted.py).
- Following: in the wrong arm, W placed at any step; in every arm, the first object that comes along with the
  gripper (O, W, another or none). Both from the saved states (outcomes.py).

Expected if the action expert follows the future: correct rescues F and leaves S alone, wrong lowers S. On F,
native is near 0, so wrong cannot lower success there and only the following measure can show it.

Secondary: full task success; steps to the subgoal; per call, how far the shown 32 steps move the object toward
its region.

## Checks

- --future native on the seed 42 episodes of 142, 1545 and 290 reproduces the normal run bitwise.
- Every call: frame zero equals the policy's observation, the future is inserted as given, the two runs of the
  call generate the same future (as in the rescue runner).
- At reset the scene copy renders the reset state exactly as the live simulator does.
- The script check above.

## Caveats fixed in advance

- 22 variants and 2 seeds show only large effects; this is a pilot.
- S has more Sensor Noise and fewer Background Textures variants than F, since these tasks have only two
  always-succeed Background Textures variants, both in task 1.
- The future is a simulator render, so a rescue shows that the future channel is enough, not that the video model
  would generate that future (as in arm B unperturbed).
- The script's grasps need not match how the policy grasps, so the shown motion can differ from the policy's own
  in more than the object. Known: Fast-WAM takes the mug's rim next to the handle and the script the opposite
  side, and Fast-WAM's gripper is tilted 5 to 10 degrees at its grasps while the script's points straight down.
- After the stop rule the policy runs on its own future; full task success mixes the script's effect with that.
