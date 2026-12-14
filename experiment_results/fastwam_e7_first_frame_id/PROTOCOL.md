# E7 Fast-WAM first_frame on ID with five seeds, protocol 12-11 KST

Fixed before the runs. The run waits for Mannes's answer on the seeds; nothing has started.

Confirmed by Jiwon, 12-11 10:13 KST.

Question: does taking away Fast-WAM's future lower closed-loop success more on OOD than on ID. E7.11 ran
first_frame (the released checkpoint's own path without a generated future) against idm on 140 OOD variants with
seeds 42 to 46, and on ID with seed 42 only: OOD 355/700 against 525/700, ID 47/50 against 50/50. With one ID seed
the two drops could only be set side by side. This run adds seeds 43 to 46 on ID under both conditions, so that ID
has the same five seeds as OOD and the difference between the two drops gets an interval.

## Runs

- Code: scripts/e7_fastwam_normal.py on feat/e7-fastwam-first-frame at 2f3855f (PR #35), from wt_e7_firstframe.
  Against a523345, which made the E7.11 runs, nothing under src changed and the script only moved the model loading
  into a function. Checkpoint libero_optional_idm_2cam224.pt with its dataset stats, action horizon 32, 10 executed
  steps per call, 30 warm-up steps, 256 x 256 cameras, rollouts recorded.
- ID: the ten original libero_10 tasks with five initial states each (50 units), seeds 43 to 46, under idm and under
  first_frame: 400 new episodes. Seed 42 is taken from the earlier runs (explore/e7_fastwam/id/normal 50/50 and
  explore/e7_firstframe/runs/id/first_frame 47/50), which gives 250 episodes per condition.
- OOD: nothing new. The 700 episodes per condition of E7.11 (explore/e7_fastwam/seeds/ood/normal and
  explore/e7_firstframe/runs/ood/first_frame).
- Queue: two lanes on queue.txt (run_e7_firstframe_id.sh), started by start.sh, output in runs/id/normal and
  runs/id/first_frame. Earlier timings were 20 min per 50 ID episodes under idm and 14 min under first_frame, so
  about 70 min on two lanes after the check.

## Check before the runs

The check runs seed 42 from 2f3855f and compares it with the saved episodes (check_repeat.py):

- OOD idm, variants 58 and 10: actions and simulator states must equal the 11-27 normal rollouts bitwise, as in the
  E7.11 smoke.
- ID first_frame, first initial state of each task (10 episodes): bitwise against the E7.11 rollouts.
- ID idm, first initial state of each task (10 episodes): the 11-26 run saved no rollouts, so success, steps, number
  of calls, termination reason, seed and initial state must be equal.

A failed check writes STOP and no seed runs.

## Analysis, fixed before the runs

Units are the 50 (task, initial state) pairs on ID and the 140 variants on OOD; each unit has five episodes per
condition (analyze_firstframe_id.py).

- Primary: the relative drop, (idm successes - first_frame successes) / idm successes, on each arm, and OOD minus
  ID. Intervals are 95% percentile bootstrap over units (10,000 resamples, each arm resampled on its own). "Larger on
  OOD" is claimed only if the interval of OOD minus ID lies above 0.
- The same in absolute terms (drop in success rate), because ID starts near 100% and OOD at 75%, so the two scales
  can disagree. Both are reported whichever way they come out.
- ID weighted to the OOD task mix: the OOD variants are spread unevenly over the ten tasks (4 to 20 per task), and
  on OOD the drop sits mostly in a few tasks (tasks 4, 6 and 9 lose 125 of the 170). Each ID unit is weighted by
  the number of OOD variants of its task, resampling initial states within task, and OOD minus ID is computed again.
- Per arm: successes per condition, exact McNemar over the (seed, unit) pairs, exact sign-flip over the per-unit
  differences.
- Descriptive: per seed and per task on both arms.

## Prediction

The relative drop on ID stays below 15% (seed 42 alone: 6%; OOD: 32%), and the interval of OOD minus ID lies above 0
on the relative scale.

## Caveats

- first_frame is the path the checkpoint was trained with, not a mask of a generated future. It says how the model
  does without a future, not what happens when a future it relies on is removed mid-computation.
- The two sets differ in more than the perturbation: OOD has one initial state per variant and an uneven task mix,
  ID has five initial states of every task. The weighted version addresses the task mix only.
- Normal ID is at 50/50 on seed 42, so ID episodes may have slack that OOD episodes do not.
- Seeds are not independent draws. The episode seed is base seed + task x 1,000,003 + initial state index, and each
  call adds its index. On ID, (seed s, state j) therefore gets the noise of (seed s + 1, state j - 1), and two
  adjacent seeds of one state use the same noise one call apart. The second point holds for the OOD seeds as well.
- Seed 42 of ID comes from earlier revisions (idm from db1b5cd with one modified file, first_frame from a523345);
  the check is what ties 2f3855f to them.
