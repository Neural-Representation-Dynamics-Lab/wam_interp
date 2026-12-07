# E7 intervention validity on LingBot-VA, results 12-06 KST

Setup and analysis as in PROTOCOL.md, fixed before any analysed episode. All runs from 1606016
(feat/e7-lingbot-validity), clean and complete: the 50 ID and 49 OOD episodes of the Fast-WAM study under --execute
native, roundtrip and render, 12-05 23:10 to 12-06 19:19 KST. Numbers from summary.json (analyze_lingbot.py), the
descriptive ones from check/closed_loop.json. Action deviation is the mean absolute difference from the native
chunk over its executed actions, in the model's normalized action space; frame differences are in uint8 units over
both cameras at 128 x 128.

Checks, all passed. Smoke on 1606016 (variant 10, seed 44): --execute native repeats the plain adapter's episode
bitwise in actions and states, and writing the generated latents back gives the native chunk in all 50 calls. In
the runs, every replacement run of a call generated the same video as the native run of that call, and the frames
were prepared as the policy's observation is (the runner stops otherwise). The closed-loop runs cover the episodes
of the native runs, and the first call of every closed-loop episode has the open-loop record of that call (50 of
50 and 49 of 49, both replacements). Render against the observations the episode then reached (reported, not a
criterion): median mean difference 0.28 agentview and 0.54 wrist on ID, 0.23 and 0.50 on OOD (Sensor Noise left
out), largest pixel 189 and 241 on ID, 219 and 224 on OOD.

## Open loop (the native chunk executed, both replacements computed at every call)

Native succeeds in 49/50 ID episodes and 38/49 OOD episodes. The OOD episodes were chosen on Fast-WAM's outcome,
not on LingBot-VA's. Medians over episodes of the per-episode median over calls, with interquartile ranges; render
minus roundtrip by exact sign-flip over episodes.

| measure | arm | roundtrip | render | render higher / lower | p |
|---|---|---|---|---|---|
| action deviation | ID | 0.0052 (0.0049 to 0.0056) | 0.0228 (0.0181 to 0.0249) | 50 / 0 | 1.8e-15 |
| | OOD | 0.0059 (0.0055 to 0.0067) | 0.0265 (0.0231 to 0.0331) | 49 / 0 | 3.6e-15 |
| latent difference | ID | 0.100 | 0.191 | 50 / 0 | 1.8e-15 |
| | OOD | 0.101 | 0.230 | 49 / 0 | 3.6e-15 |
| VAE reconstruction error | ID | 1.32 | 2.74 | 50 / 0 | 1.8e-15 |
| | OOD | 1.39 | 2.54 | 49 / 0 | 3.6e-15 |
| frame-to-frame difference | ID | 3.63 | 3.44 | 9 / 41 | 9.3e-08 |
| | OOD | 3.43 | 3.08 | 11 / 38 | 0.50 |

A render of what the model's own chunk does in the simulator moves LingBot-VA's action further than its own
decoded video does, in every episode: 4.4 times the roundtrip's deviation on ID and 4.5 times on OOD (ratio of
medians). The render's latents are 1.9 (ID) and 2.3 (OOD) times as far from the generated latents as the
roundtrip's, and the VAE reconstructs the rendered frames less well than the model's own. Rendered frames change
slightly less from one to the next than the roundtrip's on ID; on OOD the difference is not significant.

The render's frames are 5.6 (ID) and 8.2 (OOD) from the decoded native video, median over calls of the mean over
the chunk's frames.

By task (ID) the render's deviation is 0.0157 to 0.0262 against 0.0042 to 0.0062 for the roundtrip. By factor
(OOD) it is highest for Camera Viewpoints (0.0414) and Sensor Noise (0.0331) and lowest for Language Instructions
(0.0178), with the roundtrip at 0.0047 to 0.0072 throughout.

## Closed loop (the replacement executed)

| arm | native | roundtrip | render |
|---|---|---|---|
| ID (50) | 49/50 (0.90 to 1.00) | 50/50 (0.93 to 1.00) | 45/50 (0.79 to 0.96) |
| OOD (49) | 38/49 (0.64 to 0.87) | 38/49 (0.64 to 0.87) | 29/49 (0.45 to 0.72) |

Exact McNemar on the same episodes, as episodes only the first succeeds in / only the second:

| arm | roundtrip vs native | render vs native | render vs roundtrip |
|---|---|---|---|
| ID | 1 / 0, p = 1.0 | 1 / 5, p = 0.22 | 0 / 5, p = 0.0625 |
| OOD | 4 / 4, p = 1.0 | 3 / 12, p = 0.035 | 4 / 13, p = 0.049 |

Executing the roundtrip leaves success where native has it: the same count on OOD, with four episodes changing
each way. Executing the render lowers success on OOD, against native and against the roundtrip. On ID the render
is five episodes below the roundtrip and four below native, and neither difference is significant. The three
comparisons per arm are not corrected for each other, each episode ran once, and the OOD p values are close to
0.05.

Descriptive (check/closed_loop.json):
- By factor on OOD, native / roundtrip / render: Background Textures 8 / 8 / 9 of 10, Camera Viewpoints 6 / 4 / 2
  of 10, Language Instructions 2 / 2 / 2 of 2, Light Conditions 10 / 10 / 6 of 10, Objects Layout 3 / 4 / 3 of 4,
  Robot Initial States 7 / 7 / 6 of 8, Sensor Noise 2 / 3 / 1 of 5.
- The ID episodes the render fails are task 1 state 0, task 2 state 4, task 6 state 3, task 7 state 1 and task 9
  state 4. The one native fails (task 3 state 2) succeeds under both replacements.
- Where both native and the render succeed, the render episode takes more policy steps on ID: 280 against 252
  (median, more in 40 of 44, p = 5.5e-07). On OOD it is 325 against 294.5 (more in 22 of 26, p = 0.11). For the
  roundtrip the difference is not significant (ID 261 against 252, more in 34 of 49, p = 0.95; OOD 262.5 against
  284, more in 12 of 34, p = 0.11).
- How far the executed render moves the action, closed loop against open loop, per-episode median over all calls:
  0.0229 against 0.0228 on ID (p = 0.38) and 0.0311 against 0.0265 on OOD (higher in 34 of 49, p = 0.008). Over an
  episode's first ten calls it is higher in closed loop on both arms: 0.0222 against 0.0203 on ID (32 of 50,
  p = 0.006) and 0.0256 against 0.0239 on OOD (34 of 49, p = 0.022). The roundtrip over all calls is 0.0052 and
  0.0052 on ID (p = 0.23), 0.0059 and 0.0059 on OOD (p = 0.09).

## Next to Fast-WAM (fastwam_e7_validity, the same episodes)

| | Fast-WAM | LingBot-VA |
|---|---|---|
| open loop, render / roundtrip action deviation, ID | 0.0114 / 0.0044 = 2.6 | 0.0228 / 0.0052 = 4.4 |
| OOD | 0.0243 / 0.0061 = 4.0 | 0.0265 / 0.0059 = 4.5 |
| closed loop ID, native / roundtrip / render | 50 / 50 / 47 of 50 | 49 / 50 / 45 of 50 |
| closed loop OOD, native / roundtrip / render | 49 / 32 / 26 of 49 | 38 / 38 / 29 of 49 |

The deviations are in each model's own action space and are compared only as the ratio within a model. In both
models the render moves the action several times as far as the model's own decoded future, in every episode of
both arms. The closed-loop OOD rows do not read the same way: the 49 episodes are the ones Fast-WAM's normal run
solved, so its 49 is there by selection and any change to its episodes can only lose successes, while LingBot-VA's
38 is an unselected baseline. On LingBot-VA the roundtrip keeps that baseline and the render falls below it.

Reading (PROTOCOL.md): render is above roundtrip in action deviation at p < 0.05 on both arms, so a simulator
render moves LingBot-VA's action further than its own decoded video does, as on Fast-WAM. The gap appears on a
second model whose video stage is built differently (128 x 128, a frame per action step, an autoregressive
cache). Both models encode video with a Wan VAE, so this does not show the gap on another video encoder. As on
Fast-WAM, the render shows the plan only as far as the actions realise it, so render and roundtrip differ in
content as well as in path, and this study does not separate the two.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; where the analysis compares rollouts, it ran with them and
the result is in summary.json. PROTOCOL.md was fixed before the runs and is kept as it was, so its paths name the
working folders: explore/e7_checks is fastwam_e7_checks here, e7_armB fastwam_e7_unperturbed, e7_branch
fastwam_e7_branch, e7_validity fastwam_e7_validity, e7_imagined fastwam_e7_imagined, e7_matched fastwam_e7_matched,
e7_firstframe fastwam_e7_first_frame, e7_lingbot lingbot_e7_validity, e7_longwam longwam_e7_validity, e7_rescue
fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal, fastwam_e7_seeds and fastwam_e7_rescue/normal.
feat/e7-lingbot-validity, named here and in PROTOCOL.md, was a working branch and was not pushed; its commits are
in #34.
