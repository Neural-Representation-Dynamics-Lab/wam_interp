# E7 imagined condition, results 12-03 KST

Setup and measures as in PROTOCOL.md and its 12-01 amendment, revision 36809c1, all runs clean and complete. Numbers
from summary.json (analyze_imagined.py). Checks, all passed on both arms: the native rollouts equal the validity
native runs bitwise (50 ID, 49 OOD episodes), every record other than the imagined one equals theirs call by call,
and the roundtrip frames equal the decoded native future (largest difference 0).

## Open loop (the native chunk executed, all three replacements computed at every call)

Medians over episodes of the per-episode median over calls; imagined against the others by exact sign-flip over
episodes.

| measure | arm | roundtrip | imagined | render | imagined vs roundtrip | imagined vs render |
|---|---|---|---|---|---|---|
| action deviation, executed | ID | 0.0044 | 0.0088 | 0.0114 | higher in 50/50, p = 1.8e-15 | lower in 50/50, p = 1.8e-15 |
| | OOD | 0.0061 | 0.0212 | 0.0243 | higher in 49/49, p = 3.6e-15 | lower in 32/49, p = 0.29 |
| action deviation, chunk | ID | 0.0044 | 0.0102 | 0.0114 | higher in 50/50 | lower in 35/50, p = 7.7e-06 |
| | OOD | 0.0056 | 0.0259 | 0.0265 | higher in 49/49 | lower in 26/49, p = 0.69 |
| latent difference | ID | 0.081 | 0.184 | 0.226 | higher in 50/50 | lower in 50/50 |
| | OOD | 0.095 | 0.285 | 0.341 | higher in 49/49 | lower in 49/49 |
| VAE reconstruction error | ID | 1.14 | 2.14 | 2.12 | higher in 50/50 | higher in 33/50, p = 0.018 |
| | OOD | 1.11 | 1.88 | 1.83 | higher in 48/49 | higher in 44/49, p = 3.6e-07 |
| frame-to-frame difference | ID | 8.83 | 8.76 | 8.54 | p = 0.18 | higher in 36/50, p = 6.7e-05 |
| | OOD | 8.00 | 7.46 | 7.27 | p = 0.50 | higher in 43/49, p = 9.3e-08 |
| difference from the decoded native future | ID | 0 | 3.99 | 5.58 | | lower in 50/50 |
| | OOD | 0 | 8.01 | 11.66 | | lower in 49/49 |

On ID, matching the render to the imagined frames moves the executed action less than the plain render in every
episode, and about a third of the render's excess over the roundtrip goes away ((0.0114 - 0.0088) / (0.0114 -
0.0044) = 0.37). On OOD the medians are ordered the same way, but imagined is below render in only 32 of 49
episodes (p = 0.29), about a sixth of the excess ((0.0243 - 0.0212) / (0.0243 - 0.0061) = 0.17), and over the
32-step chunk the two do not differ (p = 0.69). In both arms the imagined render stays far above the roundtrip, its latents are
closer to the generated future than the plain render's, and the VAE reconstructs it no better than the plain
render and 1.7 to 1.9 times as badly as the roundtrip frames.

By factor (OOD, per-episode medians of the executed deviation, imagined / render / roundtrip, and the search
residual): Background Textures 0.0208 / 0.0230 / 0.0073, 8.97 (10 episodes); Camera Viewpoints 0.0282 / 0.0342 /
0.0063, 7.68 (10); Language Instructions 0.0092 / 0.0130 / 0.0040, 4.08 (2); Light Conditions 0.0437 / 0.0359 /
0.0067, 11.21 (10); Objects Layout 0.0115 / 0.0147 / 0.0045, 3.88 (4); Robot Initial States 0.0117 / 0.0156 /
0.0044, 4.86 (8); Sensor Noise 0.0277 / 0.0279 / 0.0061, 7.78 (5). Light Conditions is the only factor where
imagined is above render, and it has the largest residual.

## Search

| | ID | OOD |
|---|---|---|
| difference left after the search, per call (median, IQR) | 3.90 (3.30 to 4.64) | 8.28 (5.96 to 11.35) |
| by frame 1 to 8 | 3.06 to 4.11 | 4.70 to 10.04 |
| difference at the start | 4.62 | 9.43 |
| end effector apart from the render's state, largest per call | 0.83 cm (0.23 to 0.72 by frame) | 2.41 cm (0.46 to 2.21) |
| furthest object apart | 0.83 cm (0.00 to 0.70) | 2.75 cm (0.30 to 2.50) |
| start chosen: previous frame moved on by the realized motion | 71% | 69% |
| seconds per call | 41.6 | 40.4 |

The fit check on VAE-decoded renders ended at 2.22, with 1.64 for the true state's own render. The search leaves
1.8 times that on ID and 3.7 times on OOD, growing over the horizon, so part of what the imagined frames
show is not a reachable pose, and more so on OOD. What remains between imagined and roundtrip is the path plus that
unmatched content.

## Closed loop (the imagined replacement executed, OOD)

| condition | successes (Wilson 95%) | only imagined / only the other | McNemar p |
|---|---|---|---|
| imagined | 33/49 (0.53 to 0.79) | | |
| roundtrip (validity) | 32/49 (0.51 to 0.77) | 9 / 8 | 1.0 |
| render (validity) | 26/49 (0.39 to 0.66) | 14 / 7 | 0.19 |
| arm A | 19/49 (0.26 to 0.53) | 17 / 3 | 0.0026 |

By factor (arm A / render / imagined / roundtrip): Background Textures 3 / 3 / 5 / 6 of 10, Camera Viewpoints 3 / 2
/ 5 / 6 of 10, Language Instructions 1 / 1 / 2 / 2 of 2, Light Conditions 5 / 9 / 8 / 6 of 10, Objects Layout 3 /
0 / 4 / 3 of 4, Robot Initial States 4 / 8 / 6 / 7 of 8, Sensor Noise 0 / 3 / 3 / 2 of 5 (descriptive).

Executing the imagined render succeeds as often as executing the roundtrip (33 against 32, discordant 9 and 8),
and significantly more often than arm A (17 against 3). Against the plain render it is 33 against 26, which is not
significant (p = 0.19). So a replacement that goes through the simulator render path, with its content matched to
the model's imagined frames, succeeded as often as the model's own decoded future in these 49 episodes, even though
in open loop it still moves the executed action 2.0 (ID) and 3.5 (OOD) times as far as the roundtrip does. Arm A's
lower success is therefore not explained by the render path alone, which points to what its frames show. Each
episode was run once with one seed; of the three comparisons only the one with arm A is significant.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; where the analysis compares rollouts, it ran with them and
the result is in summary.json. PROTOCOL.md was fixed before the runs and is kept as it was, so its paths name the
working folders: explore/e7_checks is fastwam_e7_checks here, e7_armB fastwam_e7_unperturbed, e7_branch
fastwam_e7_branch, e7_validity fastwam_e7_validity, e7_imagined fastwam_e7_imagined, e7_matched fastwam_e7_matched,
e7_firstframe fastwam_e7_first_frame, e7_lingbot lingbot_e7_validity, e7_longwam longwam_e7_validity, e7_rescue
fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal, fastwam_e7_seeds and fastwam_e7_rescue/normal.
feat/e7-imagined, named in PROTOCOL.md, was a working branch and was not pushed; its commits are in #34.
