# Does a change detector transfer to the instant of success?

## Hold history fixed and vary one picture

At the end of an execution, take the front-camera images at T−8 and T−4. Complete that history once with T−1 and again with T. Keep the reference picture, opening bit at T−8 and all earlier inputs identical. The two calls are independent. Neither receives the other terminal picture. The first interval is seven commands, the second eight. We never tell the reader which call it is answering.

On a success, a reader must say **no at T−1 and yes at T** for the conjunction of the task requirements. On a timeout it must say no to both. The simulator stops at the first success. We checked the history and both answers against the command log. This test conditions on being close to the end and does not ask when the robot should stop. It addresses a potential confound in the [rolling history comparison](ONSET.md), where previous context could change between adjacent calls.

### What happened on the original 600 executions?

Success columns partition 506 episodes. A yes at both times is an early alarm even when the answer at T is correct. Timeout counts show how often the reader correctly rejected both pictures.

| Method | Correct pair | Both no | Both yes | Reversed | Both no on timeout /94 |
|---|---:|---:|---:|---:|---:|
| Copy the opening | 0 | 506 | 0 | 0 | 94 |
| Single image | 193 | 286 | 24 | 3 | 91 |
| Locked ensemble | 210 | 242 | 51 | 3 | 92 |
| Opening and endpoint | 214 | 247 | 45 | 0 | 91 |
| Additional end scores | 181 | 310 | 14 | 1 | 92 |
| Differences alone | 167 | 306 | 33 | 0 | 94 |
| Within-window comparison | 193 | 269 | 44 | 0 | 93 |
| Same model, alternate cutoff | 198 | 261 | 47 | 0 | 93 |

The [within-window comparison](CHANGE.md) reduced false alarms at ordinary +8 samples. It gave up exact timing here. Against opening and endpoint, it won 17 success pairs and lost 38, a difference of −4.15 percentage points. A 95% interval over starts within task was [−6.92, −1.55] and one over tasks was [−7.36, −1.56]. On the ordinary scenes the counts were 119 versus 138 out of 296. On the variants they were 74 versus 76 out of 210.

The single-image and within-window readers each got 193 pairs right but agreed on only 160 correct pairs. One pair in 600 had identical decoded end pictures. We retained all 600. The locked ensemble scored 210 pairs in this experiment and 217 when the history could move. Since both the history convention and the seven-command input differ, the gap does not isolate a single feature.

[Exact counts, uncertainty and paired comparisons](numbers/fixed-prefix.json) · [Reader selection](CHANGE.md) · [Code for reproducing the intervals](resample_change.py)

## The separate test on later starts

We designed the test after seeing the exploratory results above. We froze the models, operating points, inputs and comparison on both views before the new runs. The record is local. No public preregistration is implied. Each physical start occurs with all five policies and two appearances. The ten instructions and simulator scenes are familiar. All assignments are made without using outcomes.

Before the first new rollout on 19 December 2026 we committed to the full allocation of **200 executions**. These use 20 distinct starts (two per task), five policies, and both the ordinary and altered appearances. Of the 20 assigned appearance variants, nine change the camera, six the background and five the lighting. Both suites passed initial-state checks before collection. The scheduled mix was seven, seven and six. Two slots used the specified camera fallback for a missing unused variant. The manifest covering both assignment files has SHA-256 `d03b922c8f4a16629d6211487ea55f387529486d68879a6a51fcfa74a9d6f5a8`. No detector was tuned on this panel.

For the primary test we use **all complete +8 windows**, including the first available window. We count changes in the individual requirements. The new method must make fewer absolute errors than copying the starting bit **and** increase change F1 over the opening-and-endpoint classifier in **both** camera and reconstructed images. A stronger criterion asks whether both differences exclude zero with the right sign on each stream when entire tasks are resampled. The forecast is scored separately against the subsequent execution. It cannot make the controls pass. The exact completion comparison above is secondary.

Each score is pooled over eligible questions. We make 10,000 paired bootstrap draws retaining all policies and appearances for each start. We resample the same number of starts with replacement within each task, then separately resample ten whole tasks. The second interval measures sensitivity to task composition. It does not establish performance on unseen tasks. Seed 18122026 is used for the new panel and both boundary checks. The [earlier change analysis](CHANGE.md) used 20261217.

We also replayed the observation pipeline across devices on three ordinary task-0 examples for each policy. The locked ensemble on a laptop GPU and on the A100 agreed on 1,938 of 1,938 binary calls, two requirements on each of 969 image histories. Continuous margins differed by up to 0.04167. This numerical replay checks input alignment and the ensemble decisions for those examples. It gives no guarantee of bitwise equality or of agreement on a new example.

## What happened on the 20 new starts?

**The two point comparisons passed. The stronger criterion did not.** We collected all 200 executions. Of the 100 pairs sharing a physical start and policy, 70 succeeded under both appearances, 28 under the ordinary appearance alone, zero under the variant alone and two under neither. That gives 168 successes and 32 timeouts. These numbers describe the selected starts under the respective policy schedules.

There were 5,633 complete windows and 10,897 questions. Only 136 requirements changed. Copying the known opening value therefore made 136 errors, with zero change recall. On camera images, the within-window reader identified 83/125 gains and 5/11 losses. All 41 false alarms were predictions of a gain. F1 increased from 0.385 to 0.664. For reconstructed images the corresponding change was 0.384 to 0.674. Both streams had fewer errors than copying.

| Input | Found | False alarms | Missed | All errors | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Camera | 88 | 41 | 48 | 89 | 68.22% | 64.71% | 0.664 |
| Reconstruction | 88 | 37 | 48 | 85 | 70.40% | 64.71% | 0.674 |
| Forecast | 73 | 92 | 63 | 155 | 44.24% | 53.68% | 0.485 |

![Change detection improved on both measured controls. Error gains are less certain when resampling tasks.](figures/new-starts.png)

Errors avoided are per 1,000 questions relative to copying. The F1 difference is in percentage points relative to the classifier given the opening answer and final visual scores. Each comparison keeps the same windows. Task intervals for both F1 gains exclude zero. Those for total error gains contain zero.

| Input | Comparison | Gain | Starts, 95% | Tasks, 95% |
| --- | ---: | ---: | ---: | ---: |
| Camera | Errors avoided | +4.31 | [0.85, 8.15] | [-3.72, 11.72] |
| Camera | F1 gain | +27.90 | [14.78, 37.83] | [15.76, 37.96] |
| Reconstruction | Errors avoided | +4.68 | [1.31, 8.40] | [-2.84, 11.78] |
| Reconstruction | F1 gain | +29.01 | [16.21, 37.89] | [17.03, 38.24] |
| Forecast | Errors avoided | -1.74 | [-7.13, 4.14] | [-13.03, 6.74] |
| Forecast | F1 gain | +15.32 | [5.20, 27.27] | [3.38, 30.20] |

**Forecasts answer a different question.** We compared readings of a generated endpoint with the subsequent execution. F1 rose from 0.332 to 0.485, but the reader issued 92 false alarms for 73 correctly detected changes. That makes 155 errors, 19 more than copying. A disagreement can mean either a wrong forecast or an incorrect reading. This comparison cannot identify the source.

### How consistent was the camera result?

The following table uses real observations. Final pairs are the separate whole-task test below. Raw counts differ across policies because a timeout can supply many more windows than a quick success.

| Policy | Checks | Changes | Found | False alarms | Missed | Opening and end F1 | Within-window F1 | Final pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FastWAM IDM | 2674 | 33 | 19 | 5 | 14 | 0.437 | 0.667 | 16/32 |
| Faster-WAM | 1487 | 15 | 12 | 0 | 3 | 0.897 | 0.889 | 15/36 |
| LingBot-VA | 1816 | 21 | 10 | 2 | 11 | 0.278 | 0.606 | 13/31 |
| Long-WAM IDM | 2756 | 35 | 22 | 34 | 13 | 0.201 | 0.484 | 13/32 |
| OpenWAM | 2164 | 32 | 25 | 0 | 7 | 0.794 | 0.877 | 18/37 |

Four policies gained change F1. Faster-WAM fell by 0.008 with 15 true changes. Long-WAM supplied 34 of 41 false alarms. Across policies, a single physical start supplied 31 of 41. These are overlapping breakdowns. The primary comparison keeps that start. A large cluster of repeated errors helps explain why an analysis treating 10,897 questions as independent would be misleading. The ordinary appearance had 46 hits among 70 changes with 32 false alarms. The altered appearance had 42 among 66 with nine false alarms. These totals alone do not identify an effect of changing appearance.

### Can one starting scene reverse the result?

After seeing the false alarms, we repeated the arithmetic while leaving out each physical start in turn, then each task in turn. The two right columns give the smallest and largest reductions in errors per 1,000 questions relative to copying. They show sensitivity to individual omissions. Each omission removes both appearances and all five policies together. Positive values favor the within-window reader. Each panel retains its original inputs, models and cutoff.

| Starts | Input | Largest single share of false alarms | Omit one start | Omit one task |
| ---: | --- | ---: | ---: | ---: |
| 60 | Camera | 36/93 | [+4.00, +5.32] | [+3.19, +5.24] |
| 60 | Reconstruction | 36/92 | [+4.06, +5.38] | [+3.26, +5.28] |
| 60 | Forecast | 42/192 | [-0.19, +1.26] | [-1.33, +1.40] |
| 20 | Camera | 31/41 | [+3.63, +7.59] | [+2.90, +7.97] |
| 20 | Reconstruction | 28/37 | [+4.01, +7.69] | [+3.30, +8.07] |
| 20 | Forecast | 53/92 | [-2.48, +3.40] | [-3.18, +3.56] |

The error reduction stayed positive for observed and reconstructed images under every single omission in both panels. For forecasts scored against execution, leaving out just one start can reverse the sign in either panel. In the 20-start panel, one start supplies 53 of the 92 forecast false alarms. This helps explain why a pooled count can be unstable even though there are thousands of windows. The bootstrap can reweight more than one difficult task and therefore gives a wider range than this descriptive check.

### When exactly did the whole task finish?

Both final calls use the same earlier history. A correct success pair requires a negative followed by a positive. The other three columns exhaust errors on successes. The last column counts correctly rejected timeouts.

| Method | Correct pair /168 | Both no | Both yes | Reversed | Both no on timeout /32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copy the opening | 0 | 168 | 0 | 0 | 32 |
| Single image | 65 | 90 | 13 | 0 | 31 |
| Locked ensemble | 67 | 88 | 13 | 0 | 30 |
| Opening and endpoint | 69 | 90 | 9 | 0 | 29 |
| Additional end scores | 58 | 107 | 3 | 0 | 29 |
| Differences alone | 62 | 92 | 14 | 0 | 32 |
| Within-window comparison | 75 | 79 | 14 | 0 | 32 |
| Same model, alternate cutoff | 74 | 79 | 15 | 0 | 32 |

The within-window reader got 75/168 pairs right versus 69 for the opening-and-endpoint comparison. Both got 64 right. The new reader gained 11 and lost five. The difference of +3.57 percentage points had intervals of [−0.57, 7.64] resampling starts and [0.00, 7.69] resampling tasks. The direction differs from the exploratory 600. The gain in separate requirement F1 therefore does not establish accurate whole-task timing. The simpler differences-only method had the highest camera change F1 among these frozen variants (0.688) and 62 correct whole-task pairs. We retained the original primary method.

[Unrounded observations, paired counts and intervals](numbers/reserved.json) · [Earlier fixed-history counts](numbers/fixed-prefix.json) · [Checks](verify_held.py) · [Resampling code](resample_change.py) · [Wrist camera comparison](CAMERAS.md)
