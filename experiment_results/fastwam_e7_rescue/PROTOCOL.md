# E7 rescue with a successful rollout as the correct future (fixed 11-28 KST, before any rescue episode)

Question: when Fast-WAM Optional IDM fails an OOD variant, does it succeed if its generated future is
replaced at every call by the future of a rollout that succeeded in the same variant?

Model and protocol: as in explore/e7_fastwam (condition idm, 10 inference steps, 30 warm-up steps, horizon
32, replan 10, 256 px, 700 max policy steps), LIBERO-Plus environment.

Variants: the 49 E7 OOD variants that failed under at least one discovery seed (42 to 46) and succeeded under
at least one (variants.txt). The 13 that never succeeded need the scripted fallback and are not in this arm.

Source: for each variant, the rollout of the lowest discovery seed that solved it (sources.json).

Seeds: evaluation seeds 47 to 51, disjoint from the discovery seeds that chose the variants and sources.

Arms, both on the 49 variants x 5 evaluation seeds = 245 episodes:
- normal: no intervention (explore/e7_fastwam/eval, which also covers the 13 never-solved variants).
- rollout: scripts/e7_fastwam_rescue.py --future rollout. At every call the current simulator state is
  matched to the nearest source state after warm-up (Euclidean distance over end-effector, gripper joint
  and object positions, in metres, no constraint on direction). The source states 0, 4, ..., 32 steps after
  the match (clamped at its last state) are rendered in a copy of the variant's scene with its sensor noise,
  frame zero is the current observation, and the clip's VAE latents replace the generated future latents
  1 and 2 before the action expert reads them.

Primary measures, paired by variant and seed:
- rescue rate: share of the normal failures that rollout solves;
- break rate: share of the normal successes that rollout fails;
- success under normal and under rollout with 95% Wilson intervals, and the exact McNemar test on the 245
  pairs.
By factor, descriptive only.

Secondary, descriptive: per-call match distance, and the mean absolute difference between the source and
the generated future latents.

Checks:
- --future native (all of the above but the generated future kept) reproduces the normal seed 42 episodes
  bitwise in actions and simulator states (variants 207, 721, 1652: Background Textures, Camera
  Viewpoints, Sensor Noise).
- In every episode: the scene copy renders the reset state exactly as the live simulator, and the clip
  latents equal encode_reference_video's.
- At every call: clip frame zero equals the policy's input image, and the future the action expert reads
  equals the source latents.

Caveats fixed in advance: the variants were picked for mixed outcomes on the discovery seeds, so the
normal failure rate on the evaluation seeds is measured, not assumed; one source rollout per variant; no
ID counterpart, since Fast-WAM solved every ID episode.

## Amendment, 11-28 20:10 KST, before pairing any outcomes

Mannes asked for a fixed match threshold and a coverage report. Threshold: 2.4 cm, the median distance a
source rollout moves in one frame interval of the future (4 steps) in the match metric, pooled over the 49
sources after warm-up (16,966 states; source_motion.py writes source_motion.json). It uses no rescue or
normal episode. Before it was set, only the per-call distances of the first three rescue episodes had been
looked at (seed 47, variants 10, 26 and 58), and no paired outcome.

Reported in addition, descriptive:
- call coverage: the share of calls whose match distance is at most 2.4 cm, overall, by factor and by
  variant;
- episode coverage: the share of episodes in which every call is within it;
- the primary measures on those episodes. The distance is measured along the rescue episode itself, so an
  episode that drifts from its source both leaves the threshold and is more likely to fail; this subset is
  not a test of the rescue.
