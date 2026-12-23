# E7 Fast-WAM action-change control for first_frame, results 12-14 KST

Protocol in PROTOCOL.md, fixed and confirmed before the runs (12-11 16:18 KST). Numbers from summary.json
(analyze_change.py, fixed with the protocol). Sections marked "after the fact" are from posthoc_summary.json
(analyze_change_posthoc.py, written after the results were seen). Runs 12-11 16:18 to 12-12 19:32 KST on two lanes
of one H100, 64 tasks, none failed, from 1877de3, clean in every report.

Conditions: idm and first_frame are the E7.19 episodes. The four injections run on the IDM path with the generated
future kept and add, to the 10 executed steps of every call, a change that first_frame made at some other call of
the seed 42 normal runs: inject draws a call independently each time, seq replays the calls of one solved bank
episode in order; oodbank and idbank say which runs the change was recorded on.

## Prediction

Held. On OOD the independent draws from the OOD bank cost 9.5% of idm's successes (predicted: less than half of
first_frame's 32.4%, so below 16.2%), and first_frame's drop minus the injection's is 22.9 points with an interval
of 13.9 to 32.0 (predicted: above 0).

## Result

Successes and the relative drop against idm, 95% bootstrap over units in brackets.

| condition | ID, 50 units x 5 seeds | relative drop | OOD, 140 variants x 5 seeds | relative drop |
|---|---|---|---|---|
| idm | 249/250 | | 525/700 | |
| first_frame | 241 | 3.2% (0.8 to 6.4) | 355 | 32.4% (24.6 to 40.5) |
| inject_oodbank | 203 | 18.5% (13.3 to 24.2) | 475 | 9.5% (3.7 to 15.0) |
| inject_idbank | 242 | 2.8% (0.4 to 6.0) | 516 | 1.7% (-2.9 to 6.0) |
| seq_oodbank | 211 | 15.3% (10.8 to 20.0) | 459 | 12.6% (7.5 to 17.5) |
| seq_idbank | 239 | 4.0% (1.2 to 7.2) | 485 | 7.6% (2.8 to 12.4) |

first_frame's relative drop minus the condition's, in points, on the same resampled units. The OOD row of
inject_oodbank is the primary comparison.

| condition | ID | OOD |
|---|---|---|
| inject_oodbank | -15.3 (-21.6 to -9.2) | 22.9 (13.9 to 32.0) |
| inject_idbank | 0.4 (-2.8 to 3.6) | 30.7 (22.5 to 39.3) |
| seq_oodbank | -12.0 (-17.6 to -6.4) | 19.8 (12.7 to 27.3) |
| seq_idbank | -0.8 (-4.4 to 2.8) | 24.8 (16.7 to 33.3) |

OOD minus ID of the relative drop under one condition, and first_frame's gap minus it, in points, each arm
resampled on its own.

| condition | OOD minus ID | first_frame's gap minus it |
|---|---|---|
| first_frame | 29.2 (20.7 to 37.7) | |
| inject_oodbank | -9.0 (-17.0 to -1.2) | 38.1 (27.2 to 49.3) |
| inject_idbank | -1.1 (-6.6 to 4.0) | 30.3 (21.4 to 39.4) |
| seq_oodbank | -2.7 (-9.6 to 4.1) | 31.9 (22.8 to 41.0) |
| seq_idbank | 3.6 (-2.2 to 9.2) | 25.6 (16.6 to 34.9) |

Episodes against idm on the same (seed, unit), exact McNemar, and per-unit differences, exact sign-flip.

| arm, condition | lost | gained | McNemar p | units lower / higher / equal | sign-flip p |
|---|---|---|---|---|---|
| ID, first_frame | 9 | 1 | 0.021 | 7 / 1 / 42 | 0.055 |
| ID, inject_oodbank | 46 | 0 | 2.8e-14 | 30 / 0 / 20 | 1.9e-9 |
| ID, inject_idbank | 8 | 1 | 0.039 | 6 / 1 / 43 | 0.11 |
| ID, seq_oodbank | 39 | 1 | 7.5e-11 | 27 / 1 / 22 | 1.3e-7 |
| ID, seq_idbank | 11 | 1 | 0.0063 | 9 / 1 / 40 | 0.018 |
| OOD, first_frame | 208 | 38 | 1.5e-29 | 73 / 13 / 54 | 1.8e-12 |
| OOD, inject_oodbank | 110 | 60 | 1.5e-4 | 57 / 28 / 55 | 0.0025 |
| OOD, inject_idbank | 73 | 64 | 0.49 | 37 / 30 / 73 | 0.45 |
| OOD, seq_oodbank | 131 | 65 | 2.8e-6 | 65 / 22 / 53 | 1.5e-5 |
| OOD, seq_idbank | 94 | 54 | 0.0013 | 50 / 21 / 69 | 0.0040 |

Against first_frame on OOD: inject_oodbank solves 190 episodes first_frame fails and fails 70 it solves
(p = 5.6e-14); inject_idbank 205 and 44; seq_oodbank 168 and 64; seq_idbank 189 and 59. On ID: inject_oodbank 7
and 45 (p = 7.0e-8); inject_idbank 8 and 7 (p = 1.0); seq_oodbank 8 and 38; seq_idbank 8 and 10 (p = 0.81).

Successes per seed, 42 to 46:

| condition | ID | OOD |
|---|---|---|
| idm | 50, 49, 50, 50, 50 | 108, 105, 111, 100, 101 |
| first_frame | 47, 48, 49, 49, 48 | 67, 73, 77, 67, 71 |
| inject_oodbank | 39, 38, 44, 40, 42 | 98, 93, 95, 95, 94 |
| inject_idbank | 48, 46, 50, 49, 49 | 105, 101, 102, 102, 106 |
| seq_oodbank | 44, 44, 38, 42, 43 | 95, 94, 93, 86, 91 |
| seq_idbank | 48, 48, 47, 48, 48 | 98, 94, 96, 93, 104 |

## Size of the change

Recorded on the seed 42 normal runs, mean absolute change of the executed steps in normalized action units:
ID 0.034 over 1,234 calls (gripper dimension 0.031), OOD 0.058 over 5,352 calls (gripper 0.088). OOD minus ID of
the per-episode means is 0.018 (0.014 to 0.022). So first_frame moves the executed actions 1.7 times as much on
OOD as on ID, and 2.8 times on the gripper.

The replays use only bank episodes the normal run solved: all 50 on ID, 108 of 140 on OOD (3,112 of the 5,352
calls, mean 0.047). After the fact, looked up from the draws the runs stored: the change actually added has mean
0.058 (OOD episodes) and 0.056 (ID episodes) under inject_oodbank, 0.034 under inject_idbank, 0.046 and 0.045
under seq_oodbank, 0.034 and 0.033 under seq_idbank.

## Checks

- Before the queue, 12-11 16:29 KST (check/check.log): the record step on OOD variants 58 and 10 (seed 42) and on
  the first state of every ID task (seed 43) equals the saved normal rollouts bitwise, ALL EQUAL.
- In the analysis: the record runs repeat the saved seed 42 normal runs, 140 of 140 OOD rollouts bitwise and all
  50 ID episodes on the outcome fields (that run saved no rollouts). Every report is complete, from 1877de3 and
  clean, on the IDM path, with the checkpoint of the saved runs, and every condition covers every unit and seed.
- After the fact: the successes per condition recounted with a separate loader, and summed from the RESULT lines
  the runner printed (the run log, not in the repo), equal summary.json.

## Each arm on its own bank (after the fact)

first_frame's own change comes from ID states on ID and from OOD states on OOD. The matching injection is the ID
bank on ID and the OOD bank on OOD. OOD minus ID of the relative drop, in points:

| | OOD minus ID | first_frame's gap minus it |
|---|---|---|
| first_frame | 29.2 (20.6 to 37.7) | |
| independent draws | 6.7 (0.2 to 12.8) | 22.5 (13.0 to 32.1) |
| replay | 8.6 (2.4 to 14.3) | 20.6 (12.5 to 29.1) |

Bootstrap as above with numpy seed 1, which is why first_frame's lower bound reads 20.6 here and 20.7 above.

## Per task (after the fact)

Successes; ID has 25 episodes per task.

| task | ID idm | ID first_frame | ID inject_oodbank | ID inject_idbank | ID seq_oodbank | ID seq_idbank |
|---|---|---|---|---|---|---|
| 0 soup and tomato sauce in the basket | 25 | 23 | 25 | 23 | 24 | 25 |
| 1 cream cheese and butter in the basket | 25 | 25 | 25 | 25 | 25 | 25 |
| 2 stove on, moka pot on it | 24 | 24 | 20 | 22 | 23 | 22 |
| 3 bowl in the bottom drawer, close it | 25 | 22 | 21 | 24 | 24 | 23 |
| 4 white mug on the left plate, yellow and white mug on the right | 25 | 25 | 19 | 25 | 18 | 25 |
| 5 book in the back compartment of the caddy | 25 | 25 | 19 | 25 | 17 | 25 |
| 6 white mug on the plate, pudding to its right | 25 | 24 | 18 | 24 | 18 | 24 |
| 7 soup and cream cheese in the basket | 25 | 25 | 23 | 25 | 25 | 24 |
| 8 both moka pots on the stove | 25 | 25 | 12 | 24 | 17 | 23 |
| 9 yellow and white mug in the microwave, close it | 25 | 23 | 21 | 25 | 20 | 23 |

| task | OOD episodes | idm | first_frame | inject_oodbank | inject_idbank | seq_oodbank | seq_idbank |
|---|---|---|---|---|---|---|---|
| 0 | 85 | 78 | 68 | 75 | 77 | 71 | 78 |
| 1 | 90 | 62 | 55 | 61 | 64 | 63 | 62 |
| 2 | 100 | 80 | 75 | 78 | 81 | 73 | 80 |
| 3 | 95 | 75 | 56 | 75 | 75 | 73 | 70 |
| 4 | 100 | 67 | 7 | 54 | 64 | 44 | 61 |
| 5 | 35 | 35 | 35 | 25 | 33 | 32 | 31 |
| 6 | 75 | 48 | 5 | 40 | 45 | 41 | 38 |
| 7 | 20 | 15 | 5 | 13 | 14 | 12 | 11 |
| 8 | 35 | 22 | 28 | 11 | 15 | 16 | 17 |
| 9 | 65 | 43 | 21 | 43 | 48 | 34 | 37 |

On the two plate tasks (4 and 6) OOD goes from 115 to 12 of 175 under first_frame, to 94 under inject_oodbank and
to 85 under seq_oodbank. The injection's largest loss is on task 8 (OOD 22 to 11, ID 25 to 12 under
inject_oodbank), where first_frame loses nothing (OOD 22 to 28, ID 25 to 25).

## Per OOD factor (after the fact)

Successes of 100 episodes (20 variants x 5 seeds).

| factor | idm | first_frame | inject_oodbank | inject_idbank | seq_oodbank | seq_idbank |
|---|---|---|---|---|---|---|
| Background Textures | 41 | 31 | 44 | 46 | 43 | 41 |
| Camera Viewpoints | 59 | 36 | 63 | 66 | 60 | 58 |
| Language Instructions | 97 | 53 | 84 | 92 | 87 | 89 |
| Light Conditions | 80 | 66 | 78 | 82 | 69 | 80 |
| Objects Layout | 96 | 71 | 75 | 85 | 78 | 85 |
| Robot Initial States | 81 | 60 | 70 | 78 | 65 | 68 |
| Sensor Noise | 71 | 38 | 61 | 67 | 57 | 64 |

## Reading

- On OOD, a change with the size and profile of first_frame's, taken from other OOD states and added to runs that
  keep their future, costs 9.5% of the successes with independent draws and 12.6% replayed in order. first_frame
  costs 32.4%. The interval of the difference lies above 0 for all four injections, so the size of the action
  change reproduces about a third of first_frame's OOD drop and not the rest.
- On ID, first_frame costs what the ID-bank injection costs: 3.2% against 2.8% and 4.0%, differences of 0.4 and
  -0.8 points with intervals around 0. The small ID loss is no more than a change of that size makes anyway.
- The same injected change does not cost OOD more than ID. The OOD bank's change costs ID 18.5% and OOD 9.5%
  (OOD minus ID -9.0 points, -17.0 to -1.2); for the other three conditions the interval of OOD minus ID includes
  0. So these runs give no sign that OOD episodes break more easily when the actions change. The relative drop is
  net: OOD has 175 failed episodes that a change can turn into successes (60 gained under inject_oodbank) and ID
  has 1.
- first_frame changes the actions more on OOD than on ID, and a change of the OOD size is harmful by itself (18.5%
  on ID). With each arm on its own bank the injection has an OOD minus ID gap of 6.7 points (independent) or 8.6
  (replay), against first_frame's 29.2; the remaining 22.5 points (13.0 to 32.1) or 20.6 (12.5 to 29.1) are not
  reproduced. This comparison was added after the fact.
- The loss sits in different places. first_frame empties the two plate tasks on OOD (115 to 12 of 175), where the
  injection leaves 94 or 85. The injection loses most on the two moka pots task, where first_frame loses nothing.
- What this does not show. The injection keeps the size, the per-dimension profile and, in the replays, the order
  of first_frame's change, not its link to the scene, so it says that most of the OOD drop needs the change to be
  the one first_frame makes in that scene, not why first_frame makes it. The banks come from seed 42 only and from
  normal trajectories, the change is added in normalized action space, and the caveats of E7.19 on the two sets
  (one initial state per OOD variant, uneven task mix, related seeds) hold here too.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; check/check.log is the output of the check that compared
them before the runs, and check_repeat.py and check_smoke.py are kept as they ran. PROTOCOL.md was fixed before the
runs and is kept as it was; the working tree (wt_e7_fwmask) and the scripts that started the queue, which it names,
are not in the repo. In check_repeat.py, explore/e7_fastwam/seeds is ../fastwam_e7_seeds and
explore/e7_firstframe_id is ../fastwam_e7_first_frame_id. analyze_change.py and analyze_change_posthoc.py read this
folder, ../fastwam_e7_first_frame_id, ../fastwam_e7_normal (ID, seed 42) and ../fastwam_e7_seeds (OOD, seeds 42 to
46) and reproduce summary.json and posthoc_summary.json, except record/ood/episodes_differing_in_rollout, which
comes out null without the rollouts; summary.json is the file written where the rollouts are. The code is
scripts/e7_fastwam_action_change.py at 1877de3 (#48).
