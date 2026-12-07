# E7 Fast-WAM without its future (first_frame), protocol 12-03 KST

Question: how much does Fast-WAM's closed-loop success depend on the future it generates, on ID and on OOD.
The released Optional IDM checkpoint was trained with both of its paths (action_idm_prob 0.5): idm, where the
action expert attends to the generated future, and first_frame, where it sees only the current frame and no future
is generated. Running first_frame on the episodes of the Fast-WAM normal runs gives the model's own answer without a
future, with no intervention on its internals. This is the Fast-WAM step announced to Mannes (11-27) and raxec
(12-01), before LingBot-VA.

## Runs

- Code: scripts/e7_fastwam_normal.py with --condition first_frame, on feat/e7-fastwam-first-frame (from main 493f902,
  the option only), revision recorded in every report. Everything else as in the normal runs: checkpoint
  libero_optional_idm_2cam224.pt with its dataset stats, action horizon 32, 10 executed steps per call, 30 warm-up
  steps, 256 x 256 cameras, rollouts recorded.
- ID: the ten original libero_10 tasks with five initial states each, seed 42 (50 episodes), against
  explore/e7_fastwam/id/normal (50/50).
- OOD: the 140 sampled variants (explore/e7_fastwam/ood_a.txt and ood_b.txt), seeds 42 to 46 (700 episodes),
  against explore/e7_fastwam/seeds (525/700).
- Queue: two lanes on explore/e7_firstframe/queue.txt (run_e7_firstframe.sh), output in runs/<arm>/first_frame.

## Check before the runs

The smoke runs variants 58 and 10 with seed 42 under both conditions. idm must repeat the 11-27 normal rollouts of
those two episodes bitwise (actions and states), which also confirms the setup after the 12-03 server restart;
first_frame must complete both.

## Analysis, fixed now

- OOD, primary: per variant, successes over the five seeds under first_frame minus those under idm, compared over the
  140 variants by exact sign-flip (two-sided). Secondary: pooled successes with Wilson intervals, and exact McNemar
  over the 700 (variant, seed) pairs.
- ID: successes and exact McNemar over the 50 episodes against normal.
- Descriptive: per factor and per seed, steps to success, and the variants that fail in all five seeds under one
  condition only.
- ID and OOD are compared only descriptively: ID has one seed, and normal ID is at 50/50, so a drop on ID can be
  measured but a smaller drop on ID than on OOD cannot be tested here.
