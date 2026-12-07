# E7 condition 4 (render matched to the training pipeline), results 12-05 KST

Setup and measures as in PROTOCOL.md, revision bdc8ec6, all runs clean and complete. Numbers from summary.json
(analyze_matched.py). Episodes: the 50 ID episodes (seed 42) and the 44 OOD source episodes without sensor noise.
Checks, all passed on both arms: the native rollouts equal the validity native runs bitwise, the render records
equal theirs call by call, and the largest reset gap of the 512 x 512 scene copy is 1.13 (ID) and 1.55 (OOD)
against the limit of 3.0.

Conditions: render is the 256 x 256 render resized with PIL, as in the validity study; uncompressed is the 512 x
512 render resized with torchvision as in training; matched is uncompressed with the AV1 video round trip of the
training data in between. The roundtrip is the model's own future decoded and encoded again.

## Open loop (the native chunk executed, render, uncompressed and matched computed at every call)

Medians over episodes of the per-episode median over calls (1,234 ID and 1,540 OOD calls); pairs by exact
sign-flip over episodes, with the number of episodes in which the first is higher.

| measure | arm | roundtrip | render | uncompressed | matched | matched vs render | uncompressed vs render | matched vs uncompressed |
|---|---|---|---|---|---|---|---|---|
| action deviation, executed (primary) | ID | 0.0044 | 0.0114 | 0.0114 | 0.0122 | higher in 30/50, p = 0.014 | 19/50, p = 0.40 | higher in 39/50, p = 0.00028 |
| | OOD | 0.0061 | 0.0240 | 0.0248 | 0.0248 | higher in 28/44, p = 0.0077 | 22/44, p = 0.60 | higher in 28/44, p = 0.012 |
| action deviation, chunk | ID | 0.0044 | 0.0114 | 0.0113 | 0.0116 | 26/50, p = 0.30 | lower in 36/50, p = 0.00035 | higher in 33/50, p = 0.0015 |
| | OOD | 0.0056 | 0.0258 | 0.0259 | 0.0256 | 25/44, p = 1.0 | 23/44, p = 0.94 | 21/44, p = 0.96 |
| latent difference | ID | 0.081 | 0.226 | 0.221 | 0.221 | lower in 46/50, p = 1.1e-12 | lower in 50/50 | 33/50, p = 0.064 |
| | OOD | 0.095 | 0.340 | 0.343 | 0.351 | higher in 23/44, p = 0.0056 | 18/44, p = 0.34 | higher in 27/44, p = 0.0040 |
| VAE reconstruction error | ID | 1.14 | 2.12 | 2.25 | 2.21 | higher in 48/50 | higher in 45/50 | lower in 43/50 |
| | OOD | 1.15 | 1.87 | 1.95 | 1.93 | higher in 40/44 | higher in 41/44 | lower in 37/44 |
| frame-to-frame difference | ID | 8.83 | 8.54 | 8.67 | 8.89 | higher in 50/50 | higher in 50/50 | higher in 50/50 |
| | OOD | 8.05 | 7.27 | 7.31 | 7.52 | higher in 44/44 | higher in 43/44 | higher in 44/44 |
| difference from the decoded native future | ID | 0 | 5.58 | 5.71 | 5.71 | higher in 47/50 | higher in 49/50 | higher in 39/50, p = 0.00021 |
| | OOD | 0 | 11.71 | 11.81 | 11.82 | higher in 34/44, p = 2.4e-05 | higher in 44/44 | 21/44, p = 0.037 |

Matched is above the roundtrip in the executed action deviation in every episode of both arms.

The matched render does not move the executed action less than the plain render. It moves it slightly more: the
paired difference is +0.00016 on ID (median over episodes, p = 0.014) and +0.00045 on OOD (p = 0.0077), 1 to 2% of
the render's level. The share of the render's excess over the roundtrip that matched removes is negative, -0.11
on ID ((0.0114 - 0.0122) / (0.0114 - 0.0044)) and -0.04 on OOD; for uncompressed it is 0.01 and -0.04.
Rendering at 512 x 512 and resizing as in training changes nothing in this measure (p = 0.40 and 0.60). The small
increase comes with the video: matched is above uncompressed by 0.00026 on ID (p = 0.00028) and 0.00027 on OOD
(p = 0.012). Over the 32-step chunk matched and render do not differ (p = 0.30 and 1.0).

By the reading fixed in the protocol, the three differences matched here (rendering size, resize, video round
trip) are not what moves the action under render. What the protocol lists as still different from training (the
unknown crf and encoder version, a possible JPEG step, frame zero) is not covered by this.

Frame error (uint8 levels, median over calls with IQR, mean over a call's eight frames):

| | ID | OOD |
|---|---|---|
| uncompressed against render | 0.82 (0.72 to 0.93) | 0.80 (0.65 to 0.97) |
| matched against render | 1.75 (1.68 to 1.82) | 1.74 (1.59 to 1.84) |
| video alone (matched against uncompressed) | 1.35 (1.32 to 1.39) | 1.35 (1.29 to 1.39) |

The video alone moves the frames as far as encoding the released training frames again does (1.36, PROTOCOL.md).
By frame it is 1.31 to 1.33 for frames 1 to 7 and 1.56 (ID) and 1.55 (OOD) for frame 8, the last frame of the
video.

By task (ID, five episodes each; executed deviation, roundtrip / render / uncompressed / matched): task 0 0.0045 /
0.0111 / 0.0109 / 0.0117; 1 0.0052 / 0.0126 / 0.0130 / 0.0130; 2 0.0041 / 0.0119 / 0.0115 / 0.0114; 3 0.0042 /
0.0126 / 0.0123 / 0.0123; 4 0.0047 / 0.0104 / 0.0103 / 0.0105; 5 0.0041 / 0.0097 / 0.0094 / 0.0098; 6 0.0035 /
0.0087 / 0.0086 / 0.0094; 7 0.0054 / 0.0136 / 0.0134 / 0.0135; 8 0.0042 / 0.0106 / 0.0110 / 0.0110; 9 0.0050 /
0.0137 / 0.0143 / 0.0154.

By factor (OOD, same order): Background Textures 0.0073 / 0.0230 / 0.0240 / 0.0241 (10 episodes); Camera
Viewpoints 0.0063 / 0.0342 / 0.0350 / 0.0356 (10); Language Instructions 0.0040 / 0.0130 / 0.0125 / 0.0132 (2);
Light Conditions 0.0067 / 0.0359 / 0.0345 / 0.0373 (10); Objects Layout 0.0045 / 0.0147 / 0.0143 / 0.0150 (4);
Robot Initial States 0.0044 / 0.0156 / 0.0161 / 0.0159 (8). In no task or factor is matched near the roundtrip.

## Closed loop (the matched replacement executed)

Against the closed-loop runs of the validity study, the imagined run and arm A on the same episodes; the pairs
give the episodes where only matched and only the other succeed, with the exact McNemar p.

| condition | ID successes (Wilson 95%) | ID pairs | OOD successes (Wilson 95%) | OOD pairs |
|---|---|---|---|---|
| matched | 49/50 (0.90 to 1.00) | | 19/44 (0.30 to 0.58) | |
| roundtrip (validity) | 50/50 (0.93 to 1.00) | 0 / 1, p = 1.0 | 30/44 (0.53 to 0.80) | 5 / 16, p = 0.027 |
| render (validity) | 47/50 (0.84 to 0.98) | 2 / 0, p = 0.5 | 23/44 (0.38 to 0.66) | 5 / 9, p = 0.42 |
| imagined | | | 30/44 (0.53 to 0.80) | 3 / 14, p = 0.013 |
| arm A | | | 19/44 (0.30 to 0.58) | 7 / 7, p = 1.0 |

By factor (OOD, matched / render / roundtrip / imagined / arm A): Background Textures 2 / 3 / 6 / 5 / 3 of 10,
Camera Viewpoints 1 / 2 / 6 / 5 / 3 of 10, Language Instructions 0 / 1 / 2 / 2 / 1 of 2, Light Conditions 10 / 9 /
6 / 8 / 5 of 10, Objects Layout 2 / 0 / 3 / 4 / 3 of 4, Robot Initial States 4 / 8 / 7 / 6 / 4 of 8 (descriptive).

Executing the matched render succeeds about as often as executing the plain render: 19 against 23 of 44 on OOD
(discordant 5 and 9, p = 0.42) and 49 against 47 of 50 on ID. On OOD it succeeds less often than the roundtrip (5
and 16, p = 0.027) and the imagined render (3 and 14, p = 0.013), and as often as arm A (19 and 19). The one ID
failure (task 2, state 4) also fails under render. So the closed loop agrees with the open loop: frames made the
way the training frames were do not bring the render closer to the model's own future. Each episode was run once
with one seed, and with 44 episodes only large differences can show.

Not part of the fixed analysis (check/closed_calls.py): along the closed-loop episodes the executed replacement
moves the action from the native chunk of the same call as far in the matched runs as in the render runs. The
per-episode medians are 0.0121 against 0.0127 on ID (p = 0.13) and 0.0257 against 0.0246 on OOD (p = 0.30), and
over the first ten calls of an episode 0.0111 against 0.0113 (p = 0.90) and 0.0226 against 0.0223 (p = 0.99).

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; where the analysis compares rollouts, it ran with them and
the result is in summary.json. PROTOCOL.md was fixed before the runs and is kept as it was, so its paths name the
working folders: explore/e7_checks is fastwam_e7_checks here, e7_armB fastwam_e7_unperturbed, e7_branch
fastwam_e7_branch, e7_validity fastwam_e7_validity, e7_imagined fastwam_e7_imagined, e7_matched fastwam_e7_matched,
e7_firstframe fastwam_e7_first_frame, e7_lingbot lingbot_e7_validity, e7_longwam longwam_e7_validity, e7_rescue
fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal, fastwam_e7_seeds and fastwam_e7_rescue/normal.
feat/e7-imagined and feat/e7-matched, named in PROTOCOL.md, were working branches and were not pushed; their
commits are in #34.
