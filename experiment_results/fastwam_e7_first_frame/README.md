# E7 Fast-WAM without its future (first_frame), results 12-04 KST

Setup and analysis as in PROTOCOL.md, fixed before the runs. All first_frame runs from a523345
(feat/e7-fastwam-first-frame), clean and complete, every report under the first_frame condition; the idm runs are
the normal runs of 11-27 and 11-28 (fastwam_e7_normal and fastwam_e7_seeds). Numbers from summary.json (analyze_firstframe.py). Smoke:
idm from this code repeats the 11-27 normal rollouts of variants 58 and 10 bitwise.

## OOD (140 variants, seeds 42 to 46, the same 700 episodes under both conditions)

| condition | successes | 95% Wilson |
|---|---|---|
| idm (normal) | 525/700 | 0.72 to 0.78 |
| first_frame | 355/700 | 0.47 to 0.54 |

Primary: per variant, first_frame succeeds in fewer of the five seeds than idm in 73 variants, in more in 13 and in
as many in 54 (mean difference -1.21 of 5 seeds), exact sign-flip p = 1.8e-12. Over the 700 pairs, 208 episodes
succeed only under idm and 38 only under first_frame (exact McNemar p = 1.5e-29).

By seed, first_frame / idm of 140: 67 / 108, 73 / 105, 77 / 111, 67 / 100, 71 / 101.

| factor (100 episodes each) | first_frame | idm | variants lower / higher / equal |
|---|---|---|---|
| Background Textures | 31 | 41 | 9 / 1 / 10 |
| Camera Viewpoints | 36 | 59 | 13 / 3 / 4 |
| Language Instructions | 53 | 97 | 12 / 1 / 7 |
| Light Conditions | 66 | 80 | 8 / 2 / 10 |
| Objects Layout | 71 | 96 | 9 / 1 / 10 |
| Robot Initial States | 60 | 81 | 10 / 4 / 6 |
| Sensor Noise | 38 | 71 | 12 / 1 / 7 |

36 variants never succeed under first_frame while succeeding at least once under idm, 2 the other way (722 and
1084); 11 never succeed under either and 38 succeed in all five seeds under both. Where both conditions solve an
episode (317), the median number of policy steps is 252 under first_frame and 253 under idm.

## ID (10 tasks, 5 initial states, seed 42)

first_frame succeeds in 47/50 (0.84 to 0.98), idm in 50/50; 3 episodes succeed only under idm and none only under
first_frame (exact McNemar p = 0.25). The failures are task 0 state 1, task 3 state 2 and task 6 state 2. Where both
succeed (47), median steps are 228 and 234.

## Reading

In the path the model was trained to use without a future (action_idm_prob 0.5), it succeeds on OOD in 51% of the
episodes against 75% with its generated future, a drop in every factor, largest for Language Instructions and Sensor
Noise. On ID the drop is 3 of 50 and not significant. ID has one seed and idm is at ceiling there, so the larger
drop on OOD is descriptive and not tested (PROTOCOL.md). Unlike the Faster-WAM future mask (0/50 ID and 0/140 OOD),
this is a path the model was trained on, so the difference is what the generated future adds to a policy that can
act without it.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; where the analysis compares rollouts, it ran with them and
the result is in summary.json. PROTOCOL.md was fixed before the runs and is kept as it was, so its paths name the
working folders: explore/e7_checks is fastwam_e7_checks here, e7_armB fastwam_e7_unperturbed, e7_branch
fastwam_e7_branch, e7_validity fastwam_e7_validity, e7_imagined fastwam_e7_imagined, e7_matched fastwam_e7_matched,
e7_firstframe fastwam_e7_first_frame, e7_lingbot lingbot_e7_validity, e7_longwam longwam_e7_validity, e7_rescue
fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal, fastwam_e7_seeds and fastwam_e7_rescue/normal.
feat/e7-fastwam-first-frame, named here and in PROTOCOL.md, is the branch of #35; a523345 is in its history, merged
with main in 2f3855f.
