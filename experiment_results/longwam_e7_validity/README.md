# E7 intervention validity on Long-WAM, results 12-07 KST

Setup and analysis as in PROTOCOL.md, fixed before the main runs. All runs from affcb74
(feat/e7-longwam-validity), clean and complete: the 50 ID and 49 OOD episodes of the Fast-WAM and LingBot-VA
studies under --execute native, roundtrip and render, 12-06 21:13 to 12-07 05:05 KST. Numbers from summary.json
(analyze_longwam.py), the descriptive ones from check/closed_loop.json. Action deviation is the mean absolute
difference from the native chunk over its 10 executed actions, in the model's normalized action space; frame
differences are in uint8 units.

Checks, all passed. Smoke on affcb74 (variant 10, seed 44): --execute native repeats the plain adapter's episode
bitwise, and writing the generated latents back gives the native chunk in all 29 calls. In the runs, no call
generated a different future on a second run, every clip's latents equalled its encoded frames mixed with the
call's noise, and the scene copy rendered every reset as the live simulator did (the
runner stops otherwise). Rebuilt differs from the generated latents by at most 0.0156, bfloat16 rounding. The
closed-loop runs cover the episodes of the native runs, and the first call of every closed-loop episode has the
open-loop record of that call (50 of 50 and 49 of 49, both replacements). Render against the observations the
episode then reached (reported, not a criterion): median mean difference 0.30 agentview and 0.66 wrist on ID, 0.23
and 0.52 on OOD (Sensor Noise left out), largest pixel 245 and 243 on ID, 214 and 243 on OOD.

## Open loop (the native chunk executed, all four replacements computed at every call)

Native succeeds in 50/50 ID episodes and 36/49 OOD episodes. The OOD episodes were chosen on Fast-WAM's outcome,
not on Long-WAM's. Medians over episodes of the per-episode median over calls (1,256 ID and 1,990 OOD calls),
with interquartile ranges for the action deviation; pairs by exact sign-flip over episodes.

| measure | arm | rebuilt | renoise | roundtrip | render |
|---|---|---|---|---|---|
| action deviation | ID | 0.00096 (0.00092 to 0.00099) | 0.00558 (0.00449 to 0.00590) | 0.00109 (0.00107 to 0.00115) | 0.00231 (0.00214 to 0.00297) |
| | OOD | 0.00100 (0.00096 to 0.00107) | 0.00659 (0.00560 to 0.00926) | 0.00124 (0.00114 to 0.00166) | 0.00356 (0.00282 to 0.00678) |
| latents the action expert reads, difference from the generated ones | ID | 0.0002 | 1.014 | 0.0087 | 0.021 |
| | OOD | 0.0002 | 1.014 | 0.0098 | 0.029 |
| clean latents, difference from the model's own video | ID | | | 0.085 | 0.209 |
| | OOD | | | 0.096 | 0.285 |
| VAE reconstruction error | ID | | | 1.27 | 2.15 |
| | OOD | | | 1.18 | 1.81 |
| frame-to-frame difference | ID | | | 8.23 | 8.42 |
| | OOD | | | 6.95 | 7.37 |

| pair, action deviation | arm | first higher / lower | p | ratio of medians |
|---|---|---|---|---|
| render against roundtrip (primary) | ID | 50 / 0 | 1.8e-15 | 2.1 |
| | OOD | 49 / 0 | 3.6e-15 | 2.9 |
| roundtrip against rebuilt | ID | 50 / 0 | 1.8e-15 | 1.14 |
| | OOD | 49 / 0 | 3.6e-15 | 1.25 |
| render against renoise | ID | 0 / 50 | 1.8e-15 | 0.41 |
| | OOD | 1 / 48 | 3.1e-12 | 0.54 |

A render of what the model's own chunk does in the simulator moves Long-WAM's action further than its own decoded
video does, in every episode: 2.1 times the roundtrip's deviation on ID and 2.9 times on OOD. The roundtrip itself
is close to the rounding floor: rebuilt is 87% of its deviation on ID and 80% on OOD, although the roundtrip is
above it in every episode. Mixing the model's own clean future with another noise draw moves the action further
than the render does, in every ID episode and 48 of 49 OOD episodes: the render's deviation is 0.41 (ID) and 0.54
(OOD) of the renoise deviation.

In the other measures the render is also further from the model's own future than the roundtrip, in every
episode: 2.4 (ID) and 3.0 (OOD) times in the clean latents, 2.4 and 3.0 times in the latents the action expert
reads, and the VAE reconstructs the rendered frames less well (2.15 against 1.27 on ID, 1.81 against 1.18 on
OOD). The rendered frames change slightly more from one to the next than the decoded own video on ID (higher in 40
of 50, p = 1.8e-06); on OOD the difference is not significant (30 of 49, p = 0.056). The render's frames are 5.5
(ID) and 9.7 (OOD) from the decoded own video, median over calls of the mean over the frames.

By task (ID) the render's deviation is 0.0019 to 0.0032 against 0.0010 to 0.0012 for the roundtrip and 0.0038 to
0.0074 for renoise. By factor (OOD) it is highest for Sensor Noise (0.0101) and Background Textures (0.0052) and
lowest for Language Instructions (0.0024), with the roundtrip at 0.0011 to 0.0033 and renoise at 0.0043 to
0.0134; Sensor Noise is also the factor with the highest roundtrip and renoise deviation.

## Closed loop (the replacement executed)

| arm | native | roundtrip | render |
|---|---|---|---|
| ID (50) | 50/50 (0.93 to 1.00) | 50/50 (0.93 to 1.00) | 49/50 (0.90 to 1.00) |
| OOD (49) | 36/49 (0.60 to 0.84) | 37/49 (0.62 to 0.85) | 38/49 (0.64 to 0.87) |

Exact McNemar on the same episodes, as episodes only the first succeeds in / only the second:

| arm | roundtrip vs native | render vs native | render vs roundtrip |
|---|---|---|---|
| ID | 0 / 0, p = 1.0 | 0 / 1, p = 1.0 | 0 / 1, p = 1.0 |
| OOD | 3 / 2, p = 1.0 | 5 / 3, p = 0.73 | 5 / 4, p = 1.0 |

Neither replacement changes success detectably on either arm. On OOD the render succeeds in 38 episodes against 36
for native, with five episodes changing one way and three the other. On ID the one render failure is task 2,
initial state 0. With 50 and 49 episodes only large differences can show.

Descriptive (check/closed_loop.json):
- By factor on OOD, native / roundtrip / render: Background Textures 6 / 6 / 7 of 10, Camera Viewpoints 7 / 9 / 7
  of 10, Language Instructions 2 / 2 / 2 of 2, Light Conditions 9 / 9 / 9 of 10, Objects Layout 4 / 3 / 4 of 4,
  Robot Initial States 7 / 7 / 8 of 8, Sensor Noise 1 / 1 / 1 of 5.
- Where native and the replacement both succeed, the episodes take as many policy steps: ID 241 against 242 for
  the roundtrip (p = 0.23) and 240 against 241 for the render (p = 0.47); OOD 254.5 against 252.5 (p = 0.32) and
  252 against 252 (p = 0.77).
- How far the executed replacement moves the action, closed loop against open loop, per-episode median over all
  calls: roundtrip 0.0011 against 0.0011 on ID (p = 0.44) and 0.0013 against 0.0012 on OOD (p = 0.71); render
  0.0024 against 0.0023 on ID (p = 0.23) and 0.0038 against 0.0036 on OOD (p = 0.76). Over an episode's first ten
  calls none of the four differs either (p = 0.39 to 0.98).

## Next to Fast-WAM and LingBot-VA (fastwam_e7_validity and lingbot_e7_validity, the same episodes)

| | Fast-WAM | LingBot-VA | Long-WAM |
|---|---|---|---|
| open loop, render / roundtrip action deviation, ID | 0.0114 / 0.0044 = 2.6 | 0.0228 / 0.0052 = 4.4 | 0.00231 / 0.00109 = 2.1 |
| OOD | 0.0243 / 0.0061 = 4.0 | 0.0265 / 0.0059 = 4.5 | 0.00356 / 0.00124 = 2.9 |
| closed loop ID, native / roundtrip / render | 50 / 50 / 47 of 50 | 49 / 50 / 45 of 50 | 50 / 50 / 49 of 50 |
| closed loop OOD, native / roundtrip / render | 49 / 32 / 26 of 49 | 38 / 38 / 29 of 49 | 36 / 37 / 38 of 49 |

The deviations are in each model's own action space and are compared only as the ratio within a model. In all
three models the render moves the action further than the model's own decoded future, in every episode of both
arms. The closed-loop OOD rows read differently per model: Fast-WAM's 49 is there by selection, so any change to
its episodes can only lose successes, while LingBot-VA's 38 and Long-WAM's 36 are unselected baselines. On
LingBot-VA the render fell below that baseline; on Long-WAM it did not.

## Reading (PROTOCOL.md)

Render is above roundtrip in action deviation at p < 0.05 on both arms, so a simulator render moves Long-WAM's
action further than its own decoded video does, as on Fast-WAM and LingBot-VA, by 2.1 (ID) and 2.9 (OOD) times.
Roundtrip is above rebuilt in every episode, so decoding and encoding its own video moves the action beyond
rounding, but rounding accounts for 80 to 87% of the roundtrip's deviation. Renoise is above render on both arms,
so on this model the noise draw moves the action more than the video's content does, and replacements have to hold
the draw fixed, as they do here. The model's own video is a blurred estimate and the render is sharp, so the two
differ in more than their path, more than on the other two models. The closed loop shows no difference on either
arm, which with these counts rules out only large effects.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; where the analysis compares rollouts, it ran with them and
the result is in summary.json. PROTOCOL.md was fixed before the runs and is kept as it was, so its paths name the
working folders: explore/e7_checks is fastwam_e7_checks here, e7_armB fastwam_e7_unperturbed, e7_branch
fastwam_e7_branch, e7_validity fastwam_e7_validity, e7_imagined fastwam_e7_imagined, e7_matched fastwam_e7_matched,
e7_firstframe fastwam_e7_first_frame, e7_lingbot lingbot_e7_validity, e7_longwam longwam_e7_validity, e7_rescue
fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal, fastwam_e7_seeds and fastwam_e7_rescue/normal.
feat/e7-longwam-validity, named here and in PROTOCOL.md, is the branch of #34.
