# E7 Fast-WAM first_frame on ID with five seeds, results 12-11 11:38 KST

Protocol in PROTOCOL.md, fixed and confirmed before the runs (12-11 10:13 KST). Numbers from summary.json
(analyze_firstframe_id.py). Runs 12-11 10:14 to 11:37 KST on one H100, from 2f3855f, clean in every report.

## Prediction

Both parts held. The relative drop on ID is 3.2% (predicted below 15%), and the interval of OOD minus ID on the
relative scale is 20.7 to 37.7 points (predicted above 0).

## Result

| | idm | first_frame | relative drop | absolute drop |
|---|---|---|---|---|
| ID, 50 units x 5 seeds | 249/250 | 241/250 | 3.2% (0.8 to 6.4) | 3.2 points (0.8 to 6.4) |
| OOD, 140 variants x 5 seeds | 525/700 | 355/700 | 32.4% (24.6 to 40.5) | 24.3 points (18.0 to 30.7) |
| OOD minus ID | | | 29.2 points (20.7 to 37.7) | 21.1 points (14.2 to 28.0) |
| ID weighted to the OOD task mix | | | 3.8% (0.8 to 7.1) | 3.8 points (0.7 to 7.1) |
| OOD minus weighted ID | | | 28.6 points (20.1 to 37.3) | 20.5 points (13.5 to 27.7) |

Intervals are 95% percentile bootstrap over units, 10,000 resamples, each arm resampled on its own.

- ID alone: 9 episodes lost and 1 gained (exact McNemar p = 0.021). By unit 7 lower, 1 higher, 42 equal (exact
  sign-flip p = 0.055). So first_frame costs a little on ID too; the pair test passes 0.05 and the unit test does not.
- OOD is unchanged from E7.11: 208 lost and 38 gained (p = 1.5e-29), by variant 73 lower, 13 higher, 54 equal
  (p = 1.8e-12).
- Per seed on ID, idm and first_frame: 42: 50 and 47, 43: 49 and 48, 44: 50 and 49, 45: 50 and 49, 46: 50 and 48.
- Steps over the 240 ID episodes both conditions solve: median 232 under idm, 229 under first_frame.

## Per task

Successes under idm and first_frame; OOD episodes are variants of the task times five seeds.

| task | ID (of 25) | OOD |
|---|---|---|
| 0 soup and tomato sauce in the basket | 25, 23 | 78, 68 of 85 |
| 1 cream cheese and butter in the basket | 25, 25 | 62, 55 of 90 |
| 2 stove on, moka pot on it | 24, 24 | 80, 75 of 100 |
| 3 bowl in the bottom drawer, close it | 25, 22 | 75, 56 of 95 |
| 4 white mug on the left plate, yellow and white mug on the right | 25, 25 | 67, 7 of 100 |
| 5 book in the back compartment of the caddy | 25, 25 | 35, 35 of 35 |
| 6 white mug on the plate, pudding to its right | 25, 24 | 48, 5 of 75 |
| 7 soup and cream cheese in the basket | 25, 25 | 15, 5 of 20 |
| 8 both moka pots on the stove | 25, 25 | 22, 28 of 35 |
| 9 yellow and white mug in the microwave, close it | 25, 23 | 43, 21 of 65 |

On OOD, tasks 4, 6 and 9 lose 125 of the 170. On ID the same three tasks lose 3 of 75. On the two plate tasks
(4 and 6) OOD goes from 115 to 12 of 175, and ID from 50 to 49 of 50.

## ID episodes that fail

first_frame fails 9, all at the step limit, all solved under idm: seed 42 task 0 state 1, task 3 state 2, task 6
state 2; seed 43 task 3 state 1, task 9 state 4; seed 44 task 2 state 1; seed 45 task 3 state 2; seed 46 task 0
state 1, task 9 state 0. Two units fail twice (task 0 state 1 and task 3 state 2). idm fails 1: seed 43 task 2
state 4, at the step limit, solved under first_frame.

## Check

Passed before the runs (12-11 10:28 KST, logs/check.log): from 2f3855f, OOD idm on variants 58 and 10 and ID
first_frame on the first state of every task repeat the saved seed 42 rollouts bitwise, and ID idm on the first
state of every task repeats the outcome fields of E7.4's ID run. That run is the one PROTOCOL.md dates 11-26,
the UTC date of its report file; it ran 11-27 KST.

## Reading

- Without its generated future Fast-WAM loses a third of its OOD successes and 3% of its ID successes. The
  difference has an interval well above 0 on both scales, so for Fast-WAM the drop is larger on OOD.
- The task mix does not explain it. Weighting ID to the OOD task mix moves the difference from 29.2 to 28.6 points,
  and within the tasks that carry the OOD drop, ID loses almost nothing.
- What these runs do not separate: there is no control here (E7.2 had a current-frame mask and an injected action
  change), so "the future matters more on OOD" is not told apart from "OOD episodes break more easily when the
  policy changes at all". The other caveats in PROTOCOL.md stand: first_frame is a trained path and not a mask, the
  OOD set has one initial state per variant, ID starts at 249/250, and seeds share noise one call apart.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; check/check.log is the output of the check that compared
them before the runs, and check_repeat.py is kept as it ran. PROTOCOL.md was fixed before the runs and is kept as
it was, so its paths and those in check_repeat.py name the working folders: explore/e7_firstframe_id is this
folder, e7_firstframe is ../fastwam_e7_first_frame, and the normal runs of explore/e7_fastwam are
../fastwam_e7_normal (ID, seed 42) and ../fastwam_e7_seeds (OOD, seeds 42 to 46). analyze_firstframe_id.py reads
those folders and reproduces summary.json. The code is scripts/e7_fastwam_normal.py at 2f3855f (#35).

Added after the fact: srule_results.md, with srule_summary.json and analyze_srule.py, compares the OOD variants
that hold up across seeds with ID on these episodes (no episode was run). mask_check/ holds the open-loop check
that first_frame is the IDM path with both future frames masked from the action tokens, on the first state of five
ID tasks: check_open_loop.py as it ran from the working tree of 1877de3 (#48) before the commit, and its output.
