# E7 intervention validity, results 12-01 14:52 KST

Setup and measures as in PROTOCOL.md with its 11-30 amendment and 12-01 note. All runs clean and complete: the
ID runs and the OOD runs from seed 43 on 2875a37, the native OOD runs of seed 42 on bbfb1eb. Numbers from
summary.json (analyze_validity.py). Action deviation is the mean absolute difference from the native chunk over the
10 executed steps, in the model's action space; frame differences are in uint8 units over the paired-camera frame.

Checks, all passed: --execute native repeats the normal run (bitwise in actions and states on the 49 OOD source
episodes; in outcome, steps and calls on the 50 ID episodes); --execute roundtrip on the OOD source episodes
repeats the roundtrip runs of the arm A checks bitwise; the roundtrip frames equal the decoded native future
(largest difference 0). Render against the live observation at steps 4 and 8 (reported, not a criterion): median
mean difference 0.30 agentview and 0.68 wrist on ID, 0.22 and 0.45 on OOD (Sensor Noise left out), largest pixel
220 and 243, in the range of the 11-30 replay.

## Open loop (the native chunk executed, both replacements computed at every call)

Medians over episodes of the per-episode median over calls, with interquartile ranges; render minus roundtrip by
exact sign-flip over episodes.

| measure | arm | roundtrip | render | render higher / lower | p |
|---|---|---|---|---|---|
| action deviation, executed | ID | 0.0044 (0.0041 to 0.0050) | 0.0114 (0.0103 to 0.0131) | 50 / 0 | 1.8e-15 |
| | OOD | 0.0061 (0.0045 to 0.0071) | 0.0243 (0.0174 to 0.0329) | 49 / 0 | 3.6e-15 |
| latent difference | ID | 0.081 | 0.226 | 50 / 0 | 1.8e-15 |
| | OOD | 0.095 | 0.341 | 49 / 0 | 3.6e-15 |
| VAE reconstruction error | ID | 1.14 | 2.12 | 50 / 0 | 1.8e-15 |
| | OOD | 1.11 | 1.83 | 48 / 1 | 7.1e-15 |
| frame-to-frame difference | ID | 8.83 | 8.54 | 7 / 43 | 2.7e-07 |
| | OOD | 8.00 | 7.27 | 12 / 37 | 0.81 |

The render of what the model's own chunk does in the simulator moves the action expert away from its native chunk
in every episode, by 2.6 times the roundtrip's deviation on ID and 4.0 times on OOD (ratio of medians). Its
latents are 2.8 (ID) and 3.6 (OOD) times as far from the generated future as the roundtrip's, and the VAE reconstructs the
rendered frames less well than the model's own frames. Rendered clips change slightly less from frame to frame
than the roundtrip on ID; on OOD the difference is not significant. Over the 32-step chunk the pattern is the same
(ID 0.0114 against 0.0044, OOD 0.0265 against 0.0056).

How far the model's imagined frames are from the simulated outcome of its plan (render against the decoded native
future, median over calls by frame 1 to 8): ID 3.8, 4.5, 5.0, 5.3, 5.9, 6.2, 6.5, 6.8; OOD 6.1, 8.8, 10.4, 11.6,
12.5, 13.2, 13.8, 14.5 (per-episode median 5.6 on ID, 11.7 on OOD). The gap grows over the horizon and is about
twice as large on OOD.

Latent statistics per channel (descriptive): averaged over channels, the median channel standard deviation is
0.742 native, 0.751 roundtrip and 0.747 render on ID, 0.710, 0.719 and 0.730 on OOD; the larger latent difference of
the render is not a change in the overall scale of its latents.

By task (ID) the render's executed deviation is 0.0087 to 0.0137 against 0.0035 to 0.0054 for the roundtrip; by
factor (OOD) it is highest for Light Conditions (0.0359) and Camera Viewpoints (0.0342) and lowest for Language
Instructions (0.0130), with the roundtrip at 0.0040 to 0.0073 throughout.

## Closed loop (the replacement executed)

| arm | roundtrip | render | only render / only roundtrip | McNemar p |
|---|---|---|---|---|
| ID (50) | 50/50 (0.93 to 1.00) | 47/50 (0.84 to 0.98) | 0 / 3 | 0.25 |
| OOD (49) | 32/49 (0.51 to 0.77) | 26/49 (0.39 to 0.66) | 7 / 13 | 0.26 |

On OOD against arm A (19/49): roundtrip succeeds in 15 episodes where arm A fails and fails in 2 where it succeeds
(p = 0.0023, as in the arm A checks); render 15 and 8 (p = 0.21). The ID render failures are task 2 initial state
4, task 6 state 2 and task 8 state 3.

By factor on OOD (descriptive, arm A / render / roundtrip): Background Textures 3 / 3 / 6 of 10, Camera Viewpoints
3 / 2 / 6 of 10, Language Instructions 1 / 1 / 2 of 2, Light Conditions 5 / 9 / 6 of 10, Objects Layout 3 / 0 / 3
of 4, Robot Initial States 4 / 8 / 7 of 8, Sensor Noise 0 / 3 / 2 of 5.

So the render lies between arm A and the roundtrip in closed loop and differs significantly from neither, while in
open loop it already moves the action several times more than the roundtrip does. Rendering in the simulator what
the model's own chunk does changes what the action expert reads, even with the content being the model's own plan.
Part of the gap between arm A and the roundtrip may therefore come from the render path rather than from the
source's content; the imagined condition (fastwam_e7_imagined) compares the two directly. The render shows the
plan only as far as the actions realise it, and the frame gap from the imagined future grows over the horizon and
on OOD, so render and roundtrip differ in content as well as in path.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; where the analysis compares rollouts, it ran with them and
the result is in summary.json. PROTOCOL.md was fixed before the runs and is kept as it was, so its paths name the
working folders: explore/e7_checks is fastwam_e7_checks here, e7_armB fastwam_e7_unperturbed, e7_branch
fastwam_e7_branch, e7_validity fastwam_e7_validity, e7_imagined fastwam_e7_imagined, e7_matched fastwam_e7_matched,
e7_firstframe fastwam_e7_first_frame, e7_lingbot lingbot_e7_validity, e7_longwam longwam_e7_validity, e7_rescue
fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal, fastwam_e7_seeds and fastwam_e7_rescue/normal.
feat/e7-validity, named in PROTOCOL.md, was a working branch and was not pushed; its commits are in #34.
