# If the robot knows the current state, can it detect a change?

The simulator can tell us whether an object is already in place at a real replan. Suppose we give a reader this one bit. Can it tell whether the answer changes in the next eight commands? The answer depends on the pictures it gets and on whether we care about placing an object or losing a placement.

On 600 executions, 382 of 31,631 requirements changed between the two endpoints. Simply preserving the opening answer gives **98.79% accuracy without detecting a single change**. It even passes the original accuracy and false-positive checks on 64 of the 71 cells with repeated support. A cell is one policy, appearance suite, task and requirement, tested on both views. The original rule alone is therefore unsafe for deciding which episodes to sort by a change in goal status.

We developed the two methods below **after** seeing results on this sample. Both used earlier episodes for fitting. Treat the 600 as exploratory evidence for this comparison, even though they were new for the original [image-reader test](RESULTS.md). The [additional starts](HELD.md) are the independent check. These methods take privileged information that a general-purpose video judge does not receive.

## What changed in the reader

1. **Opening and endpoint.** Predict a change from the known bit and the calibrated score of the locked visual ensemble for one requirement. Reverse the sign of the score if the opening answer is yes. This makes stronger evidence for a change point in the same direction for both initial states.
2. **Within-window comparison.** Add separate visual scores at the start and end, their differences, and the mean and standard deviation of those differences. A background that consistently looks like a placement can elevate both scores. A comparison within the same view can cancel that offset. This explanation motivated the test. The result alone cannot identify what the network sees.
3. **Controls.** Hold the bit and the end scores fixed but drop the opening images as explicit features. Alternatively supply the bit with differences alone. The latter uses all three image times. We also report an unchanged opening, the earlier two-of-three vote, and the locked ensemble using its original decision boundary.

The first comparison uses the history-aware v06/v23/v24 score. The additional single-image scores use v01, v23 and v24. The chosen explicit comparison uses times 0 and +8. Its ensemble component still has the original history including +4. The initial bit refers to the current replan at command 0 within that window. The reader never sees the true end bit, the action, the contact flag or the remaining time. The requirement selects an output channel. No neighboring requirement or policy ID is an input.

## What happened on the camera images

![Missed changes and false alarms](figures/change-errors.png)

| Method | Changes found /382 | False alarms | Misses | Total errors | Change F1 |
|---|---:|---:|---:|---:|---:|
| Copy opening | 0 | 0 | 382 | 382 | 0.000 |
| Earlier vote | 324 | 809 | 58 | 867 | 0.428 |
| Locked ensemble | 289 | 889 | 93 | 982 | 0.371 |
| Opening and endpoint | 272 | 422 | 110 | 532 | 0.506 |
| Additional end scores | 244 | 329 | 138 | 467 | 0.511 |
| Differences alone | 176 | 29 | 206 | **235** | 0.600 |
| Within-window comparison | 228 | 93 | 154 | 247 | **0.649** |
| Same model, alternate cutoff | 230 | 107 | 152 | 259 | 0.640 |

An alarm is a predicted change when the bit at +8 equals the opening bit. This can be a mistaken placement **or** a mistaken loss. A miss means the reader kept the opening value despite a change in either direction. Change F1 is twice the number found divided by the sum of true and predicted changes. Errors are per requirement at +8. Transient events between samples are outside this definition.

The selected comparison found **225 of 366 gains and only 3 of 16 losses**. It achieved 71.0% precision, 59.7% recall and 0.718 average precision (AP). Differences alone made 12 fewer total mistakes but missed 52 more changes. The earlier vote caught 96 more changes at a cost of 716 more false alarms. Reporting F1 and absolute counts keeps these tradeoffs visible.

| Execution view | True changes | Found | False alarms, opening and endpoint → within-window | Within-window F1 |
|---|---:|---:|---:|---:|
| Ordinary | 203 | 133 | 24 → 18 | 0.751 |
| All appearance variants | 179 | 95 | 398 → 75 | 0.544 |
| ↳ Background | 49 | 32 | 143 → 46 | 0.504 |
| ↳ Camera | 73 | 33 | 186 → 10 | 0.569 |
| ↳ Lighting | 57 | 30 | 69 → 19 | 0.566 |

On background variants there were 63 errors against 49 for copying. The pooled advantage does not hold for every appearance. Model-specific F1 ranged from 0.586 on Long-WAM IDM to 0.735 on FastWAM Optional IDM. Of 190 possible cells, 119 lacked support. Of the other 71, the within-window comparison passed 59 and failed 12. Its inputs and the low frequency of changes make this a poor route to an unconditional labeler.

## Reconstructions and forecasts

| Image source | Found /382 | False alarms | Errors | Change F1 [95% interval] | Paired F1 gain over opening and endpoint [95% interval] |
|---|---:|---:|---:|---:|---:|
| Camera | 228 | 93 | 247 | 0.649 [0.579, 0.716] | +0.143 [0.054, 0.228] |
| Reconstructed | 229 | 92 | 245 | 0.651 [0.582, 0.717] | +0.146 [0.057, 0.231] |
| Forecast vs. eventual execution | 195 | 192 | 379 | 0.507 [0.437, 0.586] | +0.075 [−0.002, 0.150] |

Both controls improved F1 over opening and endpoint and made fewer mistakes than copying. Confidence intervals use 10,000 paired draws of starts within task. On camera, drawing tasks instead widens the F1 interval to [0.425, 0.821]. Neither scheme accounts for developing this method after examining the original results.

The last row asks what happened **later in the simulator**. The forecast score disagreed with execution 379 times, against 382 for copying. The difference per 1,000 questions was −0.095 [−3.071, +3.172]. We do not know which disagreements came from the forecast and which came from its reader. The live bit would also be unavailable at the next purely imagined replan. This procedure cannot provide trusted E12 labels on its own.

### How accurate would the reader have to be on imagined images?

The forecast estimate beat copying by just **three disagreements in 31,631 questions**. Suppose, for this sensitivity check only, that each generated endpoint has a definite binary answer. How many disagreements could there be between those answers and execution if the reader misread at most *k* of them? Here a misread is a discrepancy with the unknown contents of the forecast. We have no observations of those errors.

| Hypothetical maximum misreads | Possible disagreements with execution | Possible hits among 382 changes | Possible change F1 |
|---:|---:|---:|---:|
| 0 | 379 | 195 | 0.507 |
| 2 | 377–381 | 193–197 | 0.503–0.511 |
| 3 | 376–382 | 192–198 | 0.501–0.513 |
| 4 | 375–383 | 191–199 | 0.499–0.515 |
| 25 | 354–404 | 170–220 | 0.457–0.554 |
| 245 | 134–624 | 0–382 | 0–0.851 |
| No restriction | 0–31,631 | 0–382 | 0–1 |

At three errors, a tie with copying is possible. At four, the comparison could reverse. We included 245 to show what an assumption equal to the reconstruction error count would buy. **That assumption is unverified.** Even imposing the corresponding caps separately within each appearance gives a range of 0.096–0.849 for F1. None of the ranges is a confidence interval. They do not include sampling error or resolve ambiguities in generated images.

One flip changes the disagreement count by one. For F1, let *p* be the number of execution changes, *a* the hits and *b* the false alarms. Then F1 is 2*a* / (*p* + *a* + *b*). For a fixed number of favorable flips, recovering a missed change instead of removing a false alarm increases both numerator and denominator by two relative to that alternative. This cannot reduce a fraction bounded above by one. Recover misses first, then remove false alarms. To minimize F1, remove hits first. These bounds are attainable for each statistic individually, allowing arbitrary dependence among mistakes. We verified them by enumerating every binary assignment on small panels.

This sensitivity result concerns one requirement at a time. It places no restrictions on the number of successful **imagined episodes**. The directly observed [prediction test](PREDICTION.md) needs no assumption about how accurately the reader interprets generated images.

[Bounds and grouped assumptions](numbers/reading-limits.json) · [Calculation](reading_bounds.py)

## Fitting and reproducibility

We used 259 earlier development executions, with 6,845 windows, 13,185 requirement queries and 152 changes including three losses per view. Both the camera and reconstructed image of each query were included together, for 26,370 training examples and 304 positive rows. Each second-stage fit left one of ten tasks out in turn. Some upstream image networks had used this development population. We held out tasks to choose the second stage. The complete reader had already seen these tasks during training.

- [Opening and endpoint code](change_reader.py) evaluates four feature sets and three learners. The selected rule is histogram gradient boosting with up to seven leaves and a cutoff of 0.282195. We kept a separate control fit to predict the end state directly.
- [Within-window code](temporal_reader.py) compares two or three explicit image times and the two feature controls. The menu has twelve entries including controls. We selected the highest pooled out-of-fold F1 among the two time designs, with AP, Brier and a fixed name order breaking ties. We refit standardized logistic regression with C = 0.03 and retained its 0.406776 cutoff. Training AP was 0.818. The alternate cutoff maximized detections subject to 90% development precision and at least ten calls. Its 0.371994 threshold was actually **lower**, and its camera precision fell to 68.2%. The JSON suffix `_strict` describes the development constraint only.
- [Selection and first estimates](numbers/anchor-reader.json) and [all within-window results](numbers/relative-reader.json) include the comparisons on the earlier 100 episodes, development scores, number of detections and diagnostics by policy. [Pooled counts](numbers/fixed-prefix.json) let [the resampling code](resample_change.py) replay the main intervals without the underlying images. [Arithmetic checks](verify_change.py) also recover selection and link the original decisions to their source tables.

The exact end-of-episode test uses a different clock and a conjunction of requirements. See [the fixed-history results](HELD.md) for that harder test.
