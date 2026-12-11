# Faster-WAM imagined-future studies (Roadmap E1, E4, E6, E7)

How does Faster-WAM's action expert use the video expert's imagined future? The action expert never sees the imagined pixels: at 8 of its 30 layers it reads the video expert's keys and values (K/V) for the imagined frames. These studies edit those K/V, or the images the model sees, on LIBERO and measure what the robot does. Checkpoint `hustvl/FasterWAM@6bf9471`, LIBERO-Goal unless stated, replan every 16 steps with a 32-step plan unless stated.

Code: the K/V interventions, sweeps and trajectory recording are in #29. The eyes-closed modes (DREAM1-3), robot-part hiding (BODY1) and the analysis scripts for the studies below that #29 does not have follow in a separate PR on top of #29. `summaries/` holds each study's summary JSON as the frozen analysis wrote it (cluster paths shortened to `~/`).

Protocol: for every study the measure, decision rule, smallest effect of interest and prediction were written before the run, and the analysis code was frozen (sha256 in the run log). Intervals are 95% bootstrap intervals over the shared unit (episodes, scenes or tasks), paired across conditions. Status: **replicated** = the frozen rule passed again on fresh starting positions; **one run** = one pre-registered run; **lead** = found after the data; **no call** = the study's own validity check failed, so its rule gives no answer.

## 1. The actions follow the imagined future

| Finding | Numbers | Status | File |
|---|---|---|---|
| Hiding imagined frame 1 from the action expert breaks the robot; hiding the current camera frame does not | success 0.98 normal, 0.20 without frame 1, 0.96 without the current frame (same 98 tokens); 10 tasks, closed loop | one run | - |
| A clean imagined future rescues a policy blinded by image noise | one task, 30 trials: noise 0/30; + clean current frame 0/30; + clean future K/V 30/30 (blur: 15/30 vs 28/30) | one task | - |
| Future of task A, instruction for task B: the robot does A | rate A - rate B 0.81 [0.69, 0.91], 16 task pairs; B reached in 1 of 160; at half strength the told task wins (-0.48) | one run | `f2_result.json` (half strength) |
| It follows the picture in the future, not the instruction the future was generated with | picture of A, told B: 0.50 [0.41, 0.60] of the B-to-A gap (ceiling 0.60); same picture re-encoded with A's instruction: 0.004 | one run | `content_result.json` |
| A generated wrong future steers as much as a real one | generated - real 0.003 [-0.008, 0.014] of the gap | one run | `content_result.json` |
| Another episode's future moves the plan the way its imagined arm moves | correlation 0.78 [0.68, 0.84], null -0.07; 8.6x the change from a new action seed | one run | - |
| Rendered futures of motions it was never trained on drive the robot along them, against its instruction | +17 to +34 cm over 48 steps vs native, closed loop | one run | `drive_result.json` |
| Imagined object motion alone is ignored | bowl moves 15 cm, arm still: < 1 command unit along it vs ~9 for an imagined arm motion; no grasp | one run | `tk_result.json` |

## 2. What the action expert reads in the imagined future

| Finding | Numbers | Status | File |
|---|---|---|---|
| Time order: frame 1 drives steps 1-16, frame 2 steps 17-32 | 11.7 [11.2, 12.1] steps per frame (replication 11.65) | replicated | `frames_result.json` |
| Gripper timing is read to the step | imagined closes at 8 / 16 / 24 -> switch at 8.4 / 16.4 / 24.0 (slope 1.00) | one run | `grip_off_result.json` |
| Hiding frame 2 slows successes only when its steps are executed | +48.7 [31.9, 72.6] steps at replan 32, -2.3 at replan 10; success unchanged | replicated | - |
| Speed is read metrically but compressed | 0.74 [0.72, 0.77] of imagined speed differences | one run | `speed_result.json` |
| Rotation is read, compressed | 0.64 [0.62, 0.66]; yaw 0.91, roll 0.36 | one run | `rot_result.json` |
| Position: the robot moves to where the imagined arm is | offsets 2-7 cm executed at 0.80 [0.79, 0.82], mostly in steps 1-8; 9-18 cm at 0.46 (caps near 7.5 cm per chunk) | one run | `jump_result.json`, `jump2_result.json` |
| Mid-episode the position read weakens, the speed read does not | after 40 steps: position 0.43 [0.34, 0.52] vs 0.80; speed 0.85 vs 0.74 | one run | `jump3_result.json`, `ms1_speed_result.json` |
| Each imagined camera drives the motion it shows best, and the views add | up: wrist 0.45, front 0.02; sideways: front 0.56, wrist 0.32; opposite motions in the two views give 0.27 = 0.56 - 0.32 | one run | `cam_result.json`, `cf_result.json` |
| In the imagined front view the hand matters more than the arm links | sideways response 0.56; hand erased 0.21; links erased 0.36; both 0 (noise 0.5) | one run | `body_result.json` |
| "Where the arm is now" comes from the image, not the robot-state input | shifting the state input by up to 3 cm: 0.007 of full compensation; imagined offset still executed at 0.81 | one run | `pshift_result.json` |

## 3. Where in the network

| Finding | Numbers | Status | File |
|---|---|---|---|
| The video expert, not the action expert, compares imagined and present | present hidden from the action expert: offset executed 0.86 (seen 0.80); video expert's future blind to the present: 0.07, no fallback | one run | `loc_result.json`, `loc2_result.json` |
| With the present hidden, imagined motion is still followed at half strength | speed 0.39 [0.37, 0.41] vs 0.74; position 0.07 | one run | `loc3_result.json` |
| Imagined frames are read as a chain: frame 1 against the present, frame 2 against frame 1 | move only in frame 2, present hidden: 1.02 [0.99, 1.05]; move in frame 1: 0.07 | one run | `late_result.json` |
| The position read enters almost only at read layer 28 | layer 28 alone 0.60 of 0.80; any other single layer <= 0.06; all but 28: 0.14 | one run | `layer_result.json` |
| In layer 28 two heads carry it and one damps it | head 8 +0.21, head 0 +0.13, head 23 -0.13; neutralizing head 23: position 0.80 -> 0.96, speed stays 0.72 | one run | `head_result.json`, `headko_result.json` |
| Head 23 is not why the read weakens mid-episode | mid-episode 0.43 -> 0.53 without head 23 (t = 0 value 0.80) | one run | `headko2_result.json` |
| One averaged offset added to the future values steers sideways, not up | sideways +3.6 per unit (a third of a real imagined motion, 40/40 held-out scenes); up -0.27; random -0.03 | one run | `steer_result.json` |
| Imagined motions blend linearly | 25 / 50 / 75 % blends move the plan 0.27 / 0.52 / 0.76 of the way | one run | `steer_result.json` |

## 4. Does the imagined future match what happens?

| Finding | Numbers | Status | File |
|---|---|---|---|
| It predicts how this episode will deviate from the typical path | correlation at +32: 0.56 [0.49, 0.61] / 0.70 [0.59, 0.78]; real future frames 0.62 / 0.78; nearest similar state 0.30 / 0.37; velocity 0.05 / 0.11; shuffled 0.03 / 0.01 | replicated | - |
| Right in direction, not in exact position | error at +32: 4.9 / 4.1 cm; nearest similar state 3.0 / 3.2; real future frames 4.3 / 3.4 | replicated | - |
| It does not anticipate later replans | weight on what later replans did: 0.17 / 0.10; real future frames 0.89 / 0.77 | replicated | - |
| It carries its own plan's specific motion | covariance with own plan minus what happened: +1.36 [0.35, 2.60] cm2 on fresh starts; real future frames -1.33 | one run (confirms the 23 Nov lead) | - |
| A moved object: the imagined path follows it as much as the executed one | 0.53 [0.48, 0.58] vs 0.53, difference 0.00 [-0.04, 0.04]; error at +32 0.9-1.3 cm vs task mean 1.2-3.2 | one run | `oodl1_result.json` |
| At step 0 it imagines whichever task it is told | a task labeller calls the imagination under another task's instruction that task in 76/80, the scene's own task 0/80 | one run | `tax0b_result.json` |
| Mid-episode, told another task, the imagination keeps the current one | called the scene's own task 58/80 after 40 steps | lead | `tax0c_result.json` |
| Language alone does not make it imagine untrained motions | six directional instructions give the same generic shift | one run | `text_result.json` |
| Grasp buckets (24 LIBERO-90 tasks x 5 starts): a right imagined grasp comes with a right action, but the present predicts most of it | P(action right given signal right) - P(given wrong): location 0.83 imagined vs 0.69 present, edge +0.14 [0.06, 0.22]; target 0.94 vs 0.86, edge +0.08 [-0.01, 0.18]; right imagined grasp with a wrong action 1-2 of 119 | inconclusive x2 | `buckets1_result.json` |
| Failed grasps: nothing detectable beyond the present | AUC real future 0.997, imagined 0.987, current frame 0.968; imagined - current +0.019 [-0.000, 0.19] | inconclusive | `miss1c_result.json` |
| Under heavy pixel noise the imagination breaks with the policy | success 26/100; correlation 0.42, below nearest similar state 0.66 | one run | - |

Timing (a collaborator's point, code audited 3 Dec): comparing imagined and real paths must account for frame timing, controller lag, replanning and valid variation, or it measures synchronization artifacts. The correlation and error rows come from replan-32 runs that execute the whole plan, compare the measured end-effector position, and a time-shift scan picks 0; the replanning rows replay each plan in a forked simulator. Open: the typical-path baseline is aligned by clock step, not task phase; the cm error counts a valid different path as error; BUCKETS1 and TAX1 score imagined grasps 24+ steps ahead in replan-8 runs. Command-to-arrival lag is not measured.

## 5. Acting on its own imagination (eyes closed)

After step 0 the policy never sees its camera again: every later replan sees frame 4 (step 16) of the video it imagined at the previous replan, chained. Robot state stays real. 10 tasks x 10 starts per run, same starts and seeds in every arm.

| Finding | Numbers | Status | File |
|---|---|---|---|
| Short tasks (LIBERO-Goal): a small loss | camera 0.97, eyes closed 0.895 (200 episodes each, two runs); difference -0.075 [-0.14, -0.015]; successes equally fast (100 vs 100 steps); frozen start image 0/100 | replicated | `dream1_result.json`, `dream2_result.json` |
| Its imagined present beats a real past | eyes closed 0.93 vs the real camera image from 16 steps earlier 0.26 (camera 0.98); +0.67 [0.48, 0.83]; real-past successes take 2.8x the steps | one run | `dream2_result.json` |
| Long tasks (LIBERO-10, up to 700 steps): the chain drifts | camera 0.97, eyes closed 0.60; -0.37 [-0.46, -0.26], 0.30 [0.17, 0.41] worse than LIBERO-Goal; single-part task 10/10, two-part tasks 4-7/10; imagined view drifts from the camera after ~10 replans | one run | `dream3_result.json` |

LIBERO-10 and LIBERO-Goal also differ in scenes and objects, so length is not isolated (within-suite test inconclusive, -0.12 [-0.41, 0.17]).

## Negative results and withdrawn claims

| Finding | Numbers | Status | File |
|---|---|---|---|
| Swapping in another task's instruction | 0.92 vs null 0.90 | failed | - |
| Task-irrelevant edits of the imagined future are ignored (negative control) | re-textured table: up to 0.038 of the gap, 14x the seed floor at noise 0.7 | failed | `content_result.json` |
| Replanning less often rescues failures on untrained LIBERO-90 tasks | of 67 failed starts: 5 rescued at replan 32, 6 by a new seed at replan 8; -0.015 [-0.06, 0.03] | no rescue | `stall2_result.json` |
| "When stuck, the imagined arm moves backward" | sign flipped on fresh episodes: +0.79 [0.29, 1.50] cm vs about -1; the probe is refit in each run | withdrawn | `stall1_result.json`, `stall3_result.json` |
| Present-only controls for arm and object paths | fair present-only forecaster worse than the task mean in 4 / 4 runs | no call | `c1po_result.json`, `objc1_result.json` |
| Grasp taxonomy on moved objects | known-answer check 0.70, needs 0.80 | no call | `tax1_result.json` |
| "One imagined frame replaces the camera as well as the camera" | plan change 2.0x [1.75, 2.39] the seed floor; the original score was near-automatic | withdrawn wording | `dream_result.json` |

Dropped since 23 Nov: scores divided by a reference (0-100 imagination score, the alpha / (alpha + beta) share) and the round-1 correlation that shared the start position on both sides.

## What this does not show

- One model, simulator only; most mechanism tests in one kitchen layout (LIBERO-Goal).
- Most rows are one pre-registered run.
- Sections 2-3 inject scripted simulator renders as the imagined future at noise 0.5 (0.3 as a check), open loop unless stated.
- Rows marked "-" in File were computed before summaries were kept per study; their numbers are in the run log.
