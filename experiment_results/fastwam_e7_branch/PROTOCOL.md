# E7 branching arm (fixed 11-29 KST, before any branching episode)

Mannes, 11-28 16:30 KST: "Where possible, branching from the recipient's saved state at each replan is
cleaner, so the future starts where the arm actually is." 22:56: as its own arm.

Question: does the source future rescue more, or break less, than arm A when it starts where the arm is?
Arm A starts the future at the nearest source state (median 1.9 cm away on the evaluation episodes) and shows
the source's own motion from there. The branching arm shows the source's motion continued from the live state.
Sources, matching, frame zero, the variant scene with its sensor noise and the two-pass recording are those of
arm A, so a difference is the effect of where the shown motion starts.

Model and protocol as in explore/e7_rescue/PROTOCOL.md: Fast-WAM Optional IDM, condition idm, 10 inference
steps, 30 warm-up steps, horizon 32, replan 10, 256 px, 700 max policy steps.

Code: scripts/e7_fastwam_rescue.py --future branch on feat/e7-branch (41513d1). At every call:
- the scene copy takes the live episode's state: MuJoCo's integration state, the step count, and every array and
  scalar the controller and gripper keep in Python (goal, last update, gripper command);
- it is driven for 32 steps by the source actions from the matched source state on. Each action's position part
  is re-aimed from the copy's end-effector at the goal the source commanded at that step (source end-effector
  position plus its commanded step), so the arm joins the source path. Orientation and gripper commands are the
  source's. Past the source's last action the arm holds the final source position with the last gripper command;
- the states at steps 4 to 32 are rendered in the variant scene with its sensor noise, as in arm A.
There is no free parameter. At distance zero the correction is exactly zero and the actions are the source's.
Per call the script also records, for each of the eight frames, the distance (end effector, gripper joint,
objects) between the branched state and the source state arm A would show.

Copy check (clone_check_2.log, check_clone.py; one source rollout per factor, copies at steps 30, 100, 200 and
one near the end, each into a scene that was never stepped and again into the same scene afterwards): continuing
the copy with the recorded actions reproduces the recording bitwise in 17 of 28 copies, including all 7 at step
30, and differs by at most 3.4e-9 in any state coordinate over 32 steps in the other 11, the same whether the
scene was stepped before or not. Copying only the flattened state robosuite exposes (time, qpos, qvel) differs
from the first step on, by up to 3.3 (clone_check.log, the first version).

Amendment 11-29 20:46 KST, before any analysed episode: the first code (110ea41) copied only the controller goal
and the gripper command. Its smoke failed: on variant 10's source seed the first branched frame was 3.7 mm from the
source state at distance zero. The likely cause: the scene copy had never been stepped, so its controller still
held the end-effector reading from the reset. 41513d1 copies all controller and gripper values. The failed smoke is
kept in smoke_110ea41/, and check and smoke are rerun on 41513d1.

Variants: the 49 of arm A, all factors, with their source rollouts (../e7_checks/sources.json).

Episodes:
- Source episodes: each variant on its source seed (42: 30, 43: 9, 44: 8, 45: 1, 46: 1). Without intervention
  they all succeed. At the first call the live state is the source state, so the branched future must equal arm
  A's, which is checked on all 49.
- Evaluation episodes: seeds 47 to 51, 245 episodes, the same as arm A (../e7_checks/eval) and normal
  (../e7_fastwam/eval).

Already known before this protocol: on these episodes normal succeeds in 143/245 and arm A in 118/245; on the
source episodes arm A in 19/49 and roundtrip in 32/49.

Primary measures:
- Branching against arm A on the 245 evaluation episodes: successes with 95% Wilson intervals, exact McNemar over
  episodes, and with the variant as the unit, a bootstrap over the 49 variants (10,000 draws) and the exact
  sign-flip test on the per-variant difference.
- Branching against normal on the same episodes: rescue (normal failures it solves) and break (normal successes it
  fails), with the same tests.
- Source episodes: successes out of 49 under branching, against arm A and against roundtrip, exact McNemar.

Descriptive:
- by factor. For Camera Viewpoints, Objects Layout and Robot Initial States (22 variants), which have no clean
  scene, this arm is the "successful plan" future Mannes proposed for them, reported under that label;
- per call, the executed-chunk difference from the normal chunk against match distance, in the bins of the arm A
  checks (0 to 1, 1 to 2.4, 2.4 to 5, above 5 cm), next to arm A's;
- how far the branched future ends from the source path (the per-frame distance above).

Checks:
- --future native on the seed 42 episodes of variants 207, 721 and 1652 reproduces the normal run bitwise.
- Smoke (in no analysis): variant 10 on its source seed 44, whose first call must give arm A's source index,
  frames, latent difference and chunk difference exactly with zero per-frame distance; variant 705 on seed 52,
  which must complete with the branch leaving the source path at some call.
- On all 49 source episodes, the first call as in the smoke.

Order: check, smoke, the 49 source episodes, then seeds 47 to 51. Two lanes when no other job uses the GPU, the 5
Sensor Noise variants as their own tasks.

Caveats fixed in advance:
- The re-aimed actions are not what any policy produced. Where the live objects are not where the source had
  them (an object not grasped, or pushed), the branch follows the source plan anyway and the simulator shows the
  result, for example the gripper closing on nothing.
- The shift is in the future as in arm A; this arm does not remove it.
- One source rollout per variant.
