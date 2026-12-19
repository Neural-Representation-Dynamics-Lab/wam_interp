# E7 Fast-WAM action-change control for first_frame, protocol 12-11 KST

Fixed before the runs.

Confirmed by Jiwon, 12-11 16:18 KST.

Question: E7.19 found that acting without the future (first_frame) costs Fast-WAM 32.4% of its successes on OOD
and 3.2% on ID. That does not separate "the future matters more on OOD" from "OOD episodes break more easily
when the actions change at all". Mannes, 12-11: use the control of E7.2, the injected action change. If the
change first_frame makes to the executed actions is added to normal rollouts that keep their future, taken from
other states so that it keeps its size and profile but not its link to the scene, how much does success drop on
ID and on OOD, and is that less than first_frame's own drop?

## Runs

- Code: scripts/e7_fastwam_action_change.py on feat/e7-fastwam-action-change at 1877de3 (local, on top of 2f3855f,
  PR #35), from wt_e7_fwmask; start.sh writes the revision to revision.txt and refuses an uncommitted checkout. The
  commit also holds the Fast-WAM key masks, which these runs do not use. Checkpoint, protocol and episodes as in E7.19:
  libero_optional_idm_2cam224.pt, horizon 32, 10 executed steps per call, 30 warm-up steps, 256 x 256 cameras,
  rollouts recorded. Every call takes the IDM path with its generated future.
- Record, seed 42: normal rollouts on the 50 ID units and the 140 OOD variants that also store, at every call,
  first_frame's executed steps minus IDM's from the same observation and call seed (normalized actions, 10 x 7).
  These are the two banks.
- Inject, seeds 42 to 46, on the 50 ID units and the 140 OOD variants (250 and 700 episodes per condition):
  - inject_oodbank and inject_idbank: every call adds one change drawn independently from the OOD or the ID bank
    to the executed steps of its chunk.
  - seq_oodbank and seq_idbank: an episode replays, in call order, the changes of one bank episode that the
    normal run solved, cycling if it runs longer.
  Draws depend only on the episode's first call seed and the call index.
- Compared with the E7.19 episodes of the same seeds and units: idm (ID 249/250, OOD 525/700) and first_frame
  (ID 241/250, OOD 355/700). Nothing of those is rerun except in the record step.
- Queue: 64 tasks on two lanes (run_e7_fastwam_change.sh, queue_main.txt), started by start.sh. Independent draws
  run before the replays. At the earlier timings (20 min per 50 ID episodes, about 55 min per 70 OOD episodes) about
  24 hours on two lanes.

## Checks

- Before any episode (done 12-11, check_smoke.json): on one call the record wrapper returns the plain IDM actions
  bitwise and stores first_frame minus IDM; the inject wrapper returns the plain actions plus the drawn change on
  the 10 executed steps and the plain actions after.
- First task of the queue (check_repeat.py): the record step on OOD variants 58 and 10 (seed 42) and on the first
  state of each ID task (seed 43) must equal the saved normal rollouts bitwise. A failure writes STOP.
- In the analysis: the record runs against the saved seed 42 normal runs, bitwise on OOD and on outcome fields
  on ID (that run saved no rollouts). Every report complete, from the committed revision, with the checkpoint of
  the saved runs, and every condition covering every unit and seed.

## Analysis, fixed before the runs

Units, seeds, relative drop and bootstrap as in E7.19 (analyze_change.py; 10,000 resamples of units, each arm on
its own, numpy seed 0).

- Primary: on OOD, first_frame's relative drop minus the drop under inject_oodbank, both against idm on the same
  resampled units. "The injected change costs less than first_frame" is claimed only if the interval lies above 0.
- The same for inject_idbank and the two replays, and on ID.
- OOD minus ID of the relative drop under each condition, and first_frame's OOD minus ID gap (29.2 points in
  E7.19) minus the condition's.
- Per arm and condition: successes, exact McNemar over the (seed, unit) pairs against idm and against first_frame,
  exact sign-flip over the per-unit differences, successes per seed.
- Size of the recorded change (mean absolute change over calls, steps and dimensions, and on the gripper
  dimension) on ID and on OOD, and the OOD minus ID difference of the per-episode means.

## Prediction

On OOD the injected change with independent draws from the OOD bank (inject_oodbank) costs less than half of
first_frame's relative drop of 32.4%, and the interval of first_frame's drop minus the injection's lies above 0.

## Caveats

- The injected change keeps the size, the per-dimension profile and, in the replays, the order of first_frame's
  change, but not its link to the scene. If first_frame fails OOD because its change points the wrong way in that
  particular scene, this control does not reproduce it, as E7.2 already said for the mask.
- The banks come from seed 42 only. Injection on seed 42 draws from a bank that includes its own episodes.
- The change is recorded along normal trajectories. A first_frame rollout drifts to states the normal one does
  not visit, and its changes there are not in the bank.
- The change is added in the model's normalized action space, gripper dimension included.
- The caveats of E7.19 on the two sets (one initial state per OOD variant, uneven task mix, related seeds) hold
  here too.
