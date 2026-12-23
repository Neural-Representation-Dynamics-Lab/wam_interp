# E6 · What does a robot’s forecast tell us about its next move?

**1,000 policy episodes · 40 physical starts · 10 LIBERO-10 tasks · 5 policies**

[Study design and definitions](METHODS.md) · [Exact numbers](numbers/) · [Check the release](#verification)

**How closely did the robot follow its forecast?** Across 15,468 intervals in the original sample, the point tracker gave the forecast a 0.011 px advantage over a nearest-state lookup. Its 95% interval includes zero. Filtering on subsequent real tracks raised the gain to 0.961 px. A second reader, trained to estimate hand displacement, beat lookup without filtering in 10 of 10 policy and appearance combinations.

**Can we predict a change before it happens?** In the original OpenWAM and LingBot-VA sample, adding visual goal scores to an estimator with eight commands and decoded hand motion moved average precision from 0.217 to 0.591. A stronger reference that knows which object matters narrows the gain. The experiment never changes the forecast seen by the policy.

**Can we trust automatic labels of imagined goals?** In the original sample, the reader’s decoded answers agreed with execution 96.3% of the time. Simply copying the simulator answer at issuance would reach 98.8%. No generated goal labels are certified for E12.

**What replicated?** The hand reader beat lookup in 30 of 30 comparisons across policies, appearances and panels. Its average error reductions were 1.277, 1.393, 1.270 px in the original, repeat and new-scene samples, respectively. With new policy noise the paired change in that gain was +0.116 [0.016, 0.215] px.

For condition changes on complete plans, adding forecast scores moved average precision (AP) from 0.262 to 0.656 on the repeat and from 0.470 to 0.744 on new scenes. Only 18 of 2,010 new-scene queries changed. These checks reuse the same tasks.

## Which data are independent?

| Panel | Starts | Episodes | Ordinary success | Shifted success | Retained intervals |
| --- | ---: | ---: | ---: | ---: | ---: |
| [First two draws](numbers/primary-motion.json) | 30 | 600 | 295/300 | 223/300 | 10,564/15,468 |
| [Third draw](numbers/third-motion.json) | 30 | 300 | 150/150 | 106/150 | 5,379/7,789 |
| [New scenes](numbers/fresh-motion.json) | 10 | 100 | 50/50 | 38/50 | 1,754/2,521 |

The third draw repeats the original 30 starts with new policy noise. The last panel has one additional start per task and a new variant per shifted scene. All five policies run in both appearances. These are selected LIBERO-Plus variants. On the third draw there were no failed ordinary episodes. A false-positive rate among those failures is undefined.

FastWAM uses completed visual latents, OpenWAM uses joint denoising and LingBot-VA streams video. **Faster-WAM and Long-WAM use diagnostic proxies** for future representations. The pooled numbers average the five pathways explicitly. [Checkpoint revisions and schedules](numbers/design.json)

## 1. The measurement changes the answer

At each later replan, compare the forecast and execution at commands 4 and 8. Error is the mean distance to the projected simulator hand in pixels at 128 × 128. Gain is reference error minus forecast error. A positive gain favors the forecast. The local reader compares patches around the hand’s starting point. Brackets show 95% intervals over starts within task, except for the new scenes where they show the range on omitting each task.

| Panel | Lookup | Tracker | Tracked gain | Local | Local gain | Local vs fitted velocity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First two draws | 2.345 | 2.335 | +0.011 [−0.104, 0.124] | 1.068 | +1.277 [1.192, 1.359] | +0.581 [0.455, 0.699] |
| Third draw | 2.468 | 2.314 | +0.154 [−0.009, 0.313] | 1.075 | +1.393 [1.261, 1.521] | +0.573 [0.463, 0.679] |
| New scenes | 2.353 | 2.364 | −0.011 [−0.090, 0.092] | 1.083 | +1.270 [1.202, 1.358] | +0.574 [0.473, 0.710] |

![Gain over nearest-state lookup for five policies in two appearances](figures/motion.png)

In the first panel, predicting no movement gave 5.569 px error, continuing the last velocity gave 3.990 px and fitting velocity coefficients on two other starts gave 1.649 px. The same tracker made 2.075 px error on the real camera and 2.019 px on its reconstruction. Comparing two tracks directly gave 1.496 px, which is 0.839 px below the simulator-referenced error. The real and reconstructed local-reader errors were 0.433 and 0.438 px.

Changing appearance increased lookup error by 1.155 px and forecast-track error by 0.095 px. The resulting relative advantage increased by +1.060 [0.818, 1.328] px. A weaker reference explains the larger gain. The forecast itself did not get closer to the executed motion on average.

![Tracking threshold sensitivity and contribution of the reference gap](figures/filter.png)

At fixed physical motion, changing only the rendered appearance changed which windows passed the filter in 1,583/15,468 cases. Repeating the original render changed 3. The motion stayed the same in both controls.

| 2 px filter minus full population | Tracker (px) | Local reader (px) |
| --- | ---: | ---: |
| First two draws | +0.950 [0.867, 1.031] | −0.024 [−0.049, 0.001] |
| Third draw | +0.965 [0.874, 1.051] | −0.020 [−0.053, 0.013] |
| New scenes | +1.020 [0.894, 1.100] | −0.047 [−0.070, −0.018] |

The filter uses future real images. A deployed reader cannot know in advance which predictions will pass. See [paired changes](numbers/paired_changes.json) and [selection controls](numbers/sensitivity.json).

On the same starts the third draw changed unfiltered gain by +0.143 [0.032, 0.252] px for the tracker and +0.116 [0.016, 0.215] px for the local reader relative to the first two draws.

### Do the proxy decodes account for the motion result?

For this descriptive check we separate FastWAM, OpenWAM and LingBot-VA from the diagnostic visualizations of Faster-WAM and Long-WAM. Both readers use the full set of eligible later windows. The columns show error reductions in pixels.

| Panel | Group | Windows | Tracker vs lookup | Local vs lookup | Local vs fitted velocity |
| --- | ---: | ---: | ---: | ---: | ---: |
| First two draws | Three forecasts | 9,497 | −0.049 [−0.173, 0.088] | +1.216 [1.153, 1.281] | +0.546 [0.406, 0.675] |
| First two draws | Two proxies | 5,971 | +0.099 [−0.087, 0.292] | +1.369 [1.188, 1.551] | +0.633 [0.519, 0.743] |
| Third draw | Three forecasts | 4,889 | +0.171 [−0.028, 0.388] | +1.415 [1.255, 1.585] | +0.570 [0.445, 0.687] |
| Third draw | Two proxies | 2,900 | +0.128 [−0.086, 0.344] | +1.361 [1.155, 1.568] | +0.577 [0.464, 0.685] |
| New scenes | Three forecasts | 1,607 | −0.022 [−0.096, 0.063] | +1.209 [1.120, 1.290] | +0.440 [0.326, 0.612] |
| New scenes | Two proxies | 914 | +0.006 [−0.125, 0.174] | +1.362 [1.269, 1.497] | +0.776 [0.651, 0.863] |

In both the original and repeat data, the local reader improved on both baselines even with the two proxies excluded. These groups also differ in schedule and training, so this cannot isolate an architecture effect.

### Does the shift comparison survive matching the clock?

Keep replan times through the last eligible window on the shorter side of each pair. The table shows shifted minus ordinary differences in pixels. Matched time alone does not equate the progress made by the robot.

| Panel | Identical starting physics | Shared windows | Lookup error | Forecast-track error | Tracked gain | Local gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First two draws | 300/300 | 5884 | +0.975 | +0.181 | +0.794 | +0.180 |
| Third draw | 150/150 | 2931 | +1.100 | +0.203 | +0.897 | +0.271 |
| New scenes | 50/50 | 968 | +1.028 | +0.436 | +0.591 | +0.089 |

[Paired success counts, shared replan clocks, capture checks and exact training-image overlap](numbers/paired_scenes.json)

### How much motion information remains once the plan is known?

| Panel | Commands supplied | History model (px) | With forecast (px) | Error reduction (px) |
| --- | ---: | ---: | ---: | ---: |
| First two draws | 0 | 1.028 | 0.770 | +0.258 [0.218, 0.296] |
| First two draws | 1 | 0.713 | 0.638 | +0.075 [0.059, 0.090] |
| First two draws | 8 | 0.398 | 0.390 | +0.007 [0.004, 0.011] |
| Third draw | 0 | 1.037 | 0.771 | +0.266 [0.231, 0.301] |
| Third draw | 1 | 0.707 | 0.636 | +0.071 [0.055, 0.085] |
| Third draw | 8 | 0.396 | 0.389 | +0.006 [0.002, 0.010] |

The physical-history baseline and mixing weight were fitted outside the held start. The smaller residual with all eight commands quantifies overlap for this particular predictor. It cannot tell us whether the policy used video when choosing commands.

![Assignment, executed separation and error relative to predicting no difference](figures/branches.png)

With the input and history held fixed, 250/300 initial and 230/300 later pairs passed replay checks. The forecast matched its own execution in 210/250 and 170/230 pairs with half credit for ties. Only 5/230 later pairs separated by at least one pixel. At later sites every policy’s raw forecast difference had higher squared error than predicting no difference. [Branch counts and post hoc scale correction](numbers/branch_comparison.json)

## 2. What the next action chunk can tell us

These are predictions of **what happens in the simulator**. The following comparisons pool the two transfer policies, OpenWAM and LingBot-VA. Both were excluded from the downstream predictor fits. The visual networks knew the tasks and had seen some earlier LingBot-VA data. [Population definitions](METHODS.md#predicting-execution-events)

Across all five policies, requiring complete plans omits 317/680 recorded or carried-forward condition changes on the original sample. The later panels also test the commands proposed before early stops. This accounts for changes even when the robot finished before executing the entire plan.

| Panel | Target | Events / queries | Average precision | AP gain | Brier error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [First two draws](numbers/primary-prediction.json) | Finish within 8 | 138/6,082 | 0.427 → 0.837 | +0.410 [0.327, 0.476] | 0.01597 → 0.00811 |
| [First two draws](numbers/primary-prediction.json) | Finish by replan | 213/6,082 | 0.551 → 0.828 | +0.276 [0.220, 0.331] | 0.02397 → 0.01702 |
| [First two draws](numbers/primary-prediction.json) | Change, complete | 139/10,873 | 0.217 → 0.591 | +0.374 [0.309, 0.436] | 0.01141 → 0.00754 |
| [Third draw](numbers/third-prediction.json) | Finish within 8 | 66/3,076 | 0.440 → 0.802 | +0.362 | 0.01523 → 0.00787 |
| [Third draw](numbers/third-prediction.json) | Finish by replan | 105/3,076 | 0.534 → 0.791 | +0.256 [0.166, 0.345] | 0.02393 → 0.01558 |
| [Third draw](numbers/third-prediction.json) | Change, complete | 67/5,505 | 0.262 → 0.656 | +0.394 [0.286, 0.490] | 0.01063 → 0.00695 |
| [Third draw](numbers/third-prediction.json) | Change, issued | 127/5,666 | 0.266 → 0.652 | +0.386 [0.307, 0.459] | 0.02012 → 0.01391 |
| [New scenes](numbers/fresh-prediction.json) | Finish within 8 | 21/1,095 | 0.476 → 0.882 | +0.406 | 0.01336 → 0.00585 |
| [New scenes](numbers/fresh-prediction.json) | Finish by replan | 34/1,095 | 0.558 → 0.813 | +0.255 [0.221, 0.300] | 0.02160 → 0.01463 |
| [New scenes](numbers/fresh-prediction.json) | Change, complete | 18/2,010 | 0.470 → 0.744 | +0.274 [0.207, 0.432] | 0.00690 → 0.00383 |
| [New scenes](numbers/fresh-prediction.json) | Change, issued | 39/2,060 | 0.352 → 0.712 | +0.360 | 0.01631 → 0.00988 |

The finish baseline has current state, the first command and opening scores. Change tests already have eight commands and decoded hand displacement. The complete test omits short plans. The issued test keeps successful early stops and any known eight-command outcome, using the full proposed prefix. Lower Brier error is better.

![Prediction of completion and changes across cohorts in the two transfer policies](figures/prediction.png)

**Third draw, issued plans.** OpenWAM 0.280 → 0.712 AP and 0.02140 → 0.01417 Brier error · LingBot-VA 0.245 → 0.586 AP and 0.01828 → 0.01353 Brier error.

**New scenes, issued plans.** OpenWAM 0.398 → 0.759 AP and 0.01481 → 0.00792 Brier error · LingBot-VA 0.321 → 0.684 AP and 0.01843 → 0.01267 Brier error.

### Does it matter which object the visual scores describe?

A stronger reference identifies the object and destination for each requirement. We then add both forecast score sets with their identities hidden by sorting, only the queried score set, or the correctly assigned sets. All three share the same reference. Each column reports AP on the same issued questions. We compare downstream fits that exclude the test task with fits that can use other starts from that task.

| Panel | Task in fit | Reference | Sorted | Queried | Assigned | Assigned − reference | Assigned − sorted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First two draws | Excluded | 0.300 | 0.553 | 0.546 | 0.542 | +0.242 [0.178, 0.300] | −0.011 [−0.033, 0.015] |
| First two draws | Other starts | 0.670 | 0.726 | 0.707 | 0.713 | +0.042 [−0.027, 0.115] | −0.014 [−0.039, 0.015] |
| Third draw | Excluded | 0.387 | 0.592 | 0.657 | 0.660 | +0.273 [0.206, 0.328] | +0.068 [0.024, 0.114] |
| Third draw | Other starts | 0.584 | 0.655 | 0.685 | 0.680 | +0.097 [0.033, 0.172] | +0.025 [−0.027, 0.089] |
| New scenes | Excluded | 0.511 | 0.632 | 0.734 | 0.747 | +0.235 [0.201, 0.323] | +0.114 [0.093, 0.138] |
| New scenes | Other starts | 0.682 | 0.758 | 0.830 | 0.821 | +0.139 [0.076, 0.200] | +0.063 [0.035, 0.077] |

In the original sample with familiar tasks, the reference alone achieved 0.670 AP. Correctly assigned scores achieved 0.713, compared with 0.726 for sorted scores. The larger gain under the simpler comparison therefore cannot by itself show that the policy tracks the correct object. Scores can instead signal the phase of motion.

### Could the proposed commands alone explain the completion result?

We recorded eight commands before execution on the third draw, even if the rollout ended early. The task is to predict success within those eight commands. Each arrow adds forecast scores from +4 and +8. These auxiliary models trained on the other tasks in the three development policies. They leave the original predictors unchanged.

| Third draw | Commands | Finishes / plans | AP | AP gain | Brier error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | 0 | 66/3,076 | 0.450 → 0.733 | +0.283 [0.148, 0.417] | 0.01555 → 0.00893 |
| Pooled | 1 | 66/3,076 | 0.455 → 0.724 | +0.269 [0.137, 0.400] | 0.01553 → 0.00916 |
| Pooled | 8 | 66/3,076 | 0.458 → 0.743 | +0.285 [0.179, 0.383] | 0.01560 → 0.00940 |
| Pooled | 8 + summaries | 66/3,076 | 0.460 → 0.737 | +0.277 [0.183, 0.367] | 0.01558 → 0.00952 |
| Pooled, logistic | 8 | 66/3,076 | 0.339 → 0.702 | +0.363 [0.292, 0.434] | 0.01869 → 0.01112 |
| OpenWAM | 8 | 44/1,808 | 0.548 → 0.843 | +0.295 [0.161, 0.433] | 0.01664 → 0.00914 |
| LingBot-VA | 8 | 22/1,268 | 0.331 → 0.570 | +0.239 [0.092, 0.370] | 0.01411 → 0.00978 |

With the entire prefix available, adding the visual scores changed AP by +0.285 [0.179, 0.383]. This measures incremental predictive value for these estimators. It cannot show whether the policy needed the video to act. [Completion design](METHODS.md#completion-given-all-proposed-actions)

### Did assigning the correct object help in both transfer policies?

We fixed the following test before the third draw. With familiar tasks, assigned scores must raise AP and reduce Brier error for each transfer policy and for their pooled sample. Entries show AP / Brier error.

| Third draw | Reference | Sorted | Assigned |
| --- | ---: | ---: | ---: |
| OpenWAM | 0.636 / 0.01423 | 0.707 / 0.01292 | 0.727 / 0.01135 |
| LingBot-VA | 0.516 / 0.01409 | 0.602 / 0.01284 | 0.628 / 0.01177 |
| Pooled | 0.584 / 0.01417 | 0.655 / 0.01289 | 0.680 / 0.01153 |

The comparison with the physical reference **passed**. The comparison with sorted scores **passed**. This is a directional consistency rule. [Protocol, uncertainty and limits](METHODS.md#which-object-does-the-score-refer-to)

### Which plans enter the identity test?

![Assigned minus sorted average precision as shorter plans and earlier successes enter the target-identity test](figures/support.png)

On the repeat, assigned minus sorted AP was −0.026 [−0.077, 0.049] on complete plans and +0.025 [−0.027, 0.089] across eligible plans. Carrying successful stops forward added 58 changes in just 110 queries. The paired difference between the two gaps was +0.051 [0.016, 0.079]. The two gaps themselves both have intervals spanning zero.

This exploratory check reuses the same predictions. The mix of events changes with the inclusion rule. A policy can therefore pass the directional rule on one population while the evidence for explicit object assignment remains uncertain. [Counts and Brier contributions](numbers/sensitivity.json)

On new starts, the assigned-minus-sorted AP gaps were +0.020 on complete plans, +0.021 on all observed endpoints and +0.063 [0.035, 0.077] after carrying successes forward. The bracket here is a task-omission range.

### Does the score rise when the task finishes?

Here we restrict attention to the last plan of an episode that **succeeded within eight commands**. Across all five policies, does the larger score increase occur in the half that contains the first success? We also compare pairs of plans for the same policy, task and appearance with opposite finish times. A score of 0.5 means the correct assignment and the swapped assignment tie on average.

![Correct early or late timing, counts and majority baselines by policy](figures/timing.png)

| Panel | Eligible / successes | Early / late | Correct half | Pairs | Matched score | Different starts only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First two draws | 355/518 | 180 / 175 | 75.5% | 274 | 0.776 [0.705, 0.864] | 0.784 |
| Third draw | 164/256 | 86 / 78 | 76.8% | 47 | 0.800 [0.675, 0.969] | 0.800 |
| New scenes | 67/88 | 40 / 27 | 70.1% | 0 | — | — |

The matched score averages cells within task and then tasks. A plan can enter multiple pairs. The additional starts allow individual timing scores only. On the repeat many resamples lack a comparison for at least one task, so the supported set varies.

A separate predictive test supplies physical history, commands and the endpoint score. Does adding the midpoint help predict an early finish on these same selected plans? The table gives Brier error. Positive reductions favor access to the midpoint.

| Panel | Commands | Finishes | Endpoint | With midpoint | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| First two draws | 1 | 355 | 0.2523 | 0.1942 | +0.058 [0.042, 0.073] |
| Third draw | 1 | 164 | 0.2755 | 0.2119 | +0.064 [0.033, 0.093] |
| Third draw | 8 | 164 | 0.2662 | 0.2342 | +0.032 [0.017, 0.047] |
| New scenes | 1 | 67 | 0.2117 | 0.1928 | +0.019 [0.012, 0.028] |

The eight-command test uses a separate fit. These retrospective comparisons cannot trigger a stop during deployment. [Time bins, pair support and controls](METHODS.md#timing-among-successful-plans)

## 3. What the automated reader can establish

The simulator provides a known answer for each observed episode. The codec control reads a reconstruction of the same state. Passing both is necessary for this screen. Neither supplies a reference for a generated scene.

| Panel | Reader | Real errors | FP / FN | Codec errors | Pass / supported | Supported / total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [First two draws](numbers/primary-observer.json) | Committee | 863/30,773 | 545 / 318 | 863 | 70/99 | 99/190 |
| [First two draws](numbers/primary-observer.json) | Two of three | 758/30,773 | 470 / 288 | 757 | 75/99 | 99/190 |
| [First two draws](numbers/primary-observer.json) | Scene calibration | 568/30,773 | 368 / 200 | 606 | 79/99 | 99/190 |
| [Third draw](numbers/third-observer.json) | Committee | 373/15,515 | 244 / 129 | 366 | 21/33 | 33/190 |
| [Third draw](numbers/third-observer.json) | Two of three | 295/15,515 | 187 / 108 | 282 | 24/33 | 33/190 |
| [Third draw](numbers/third-observer.json) | Scene calibration | 369/15,515 | 218 / 151 | 349 | 23/33 | 33/190 |
| [New scenes](numbers/fresh-observer.json) | Committee | 118/5,106 | 52 / 66 | 122 | 0/2 | 2/190 |
| [New scenes](numbers/fresh-observer.json) | Two of three | 107/5,106 | 53 / 54 | 114 | 0/2 | 2/190 |

The basic screen requires at least one positive and 50 negatives per policy, appearance and requirement, balanced accuracy ≥85% and false-positive rate ≤2% on both views. The three-reader vote was chosen on the initial sample. Scene calibration additionally uses labels from other policies on the same starts. No single pooled accuracy licenses all cells.

The stronger screen requires examples of each class from at least two starts in the initial sample. The third draw rechecks that frozen list. A shortage of evidence stays in the denominator.

| Reader | Originally selected | Pass again | Fail | Insufficient support |
| --- | ---: | ---: | ---: | ---: |
| Committee | 54 | 5 | 4 | 45 |
| Vote | 55 | 8 | 3 | 44 |

**What prevented rechecking?** On the repeat the selected committee cells included 8 with no positives, 5 more with fewer than 51 total observations, and 32 more with fewer than 50 negatives. Taking each of the original draws separately also left only 16 and 16 cells testable. Those two draws contributed to selection.

Across the original list on the third draw, including unsupported cells, the committee made 77/2,665 false positive calls on real negative views. They occurred in 11/141 episodes with relevant negatives. Leaving out one start moved the pooled rate between 1.37% and 3.18%. A pooled rate cannot qualify an individual condition.

### How often did the initial answer stay true?

| Panel | Changes | Copy initial truth | Forecast agreement | Changes caught | False switches | Switch precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [First two draws](numbers/primary-readings.json) | 363/30,773 | 98.8% | 96.3% | 218/363 | 988 | 18.1% |
| [Third draw](numbers/third-readings.json) | 162/15,515 | 99.0% | 96.7% | 100/162 | 448 | 18.2% |
| [New scenes](numbers/fresh-readings.json) | 55/5,106 | 98.9% | 96.6% | 31/55 | 151 | 17.0% |

The copy baseline knows the initial simulator answer. A false switch is a reading that differs from that answer when the executed condition did not change. The model might have pictured a different outcome. These data alone cannot separate forecast error from reader error.

### Can the reader see a change in a real image?

The same reader also sees the true +8 camera view in a separate control. Both columns use execution truth. Shared misses count forecast misses that the control also misses.

| Panel | Reader | Real hits | Forecast hits | Real false switches | Forecast false switches | Shared / forecast misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First two draws | Committee | 271/363 | 218/363 | 771/30,410 | 988/30,410 | 83/145 |
| First two draws | Vote | 299/363 | 247/363 | 694/30,410 | 919/30,410 | 53/116 |
| Third draw | Committee | 126/162 | 100/162 | 337/15,353 | 448/15,353 | 31/62 |
| Third draw | Vote | 137/162 | 114/162 | 270/15,353 | 364/15,353 | 21/48 |
| New scenes | Committee | 43/55 | 31/55 | 106/5,051 | 151/5,051 | 11/24 |
| New scenes | Vote | 50/55 | 36/55 | 102/5,051 | 117/5,051 | 5/19 |

We can measure reading errors on real scenes. On generated scenes even shared misses cannot tell us which errors the reader caused. [Selection and transition checks](METHODS.md#what-can-a-single-draw-verify)

### Can a reader distinguish success from one step before success?

| Observation grid | Detected stops | False stops | Both T−1 and T right | Early in episode |
| --- | ---: | ---: | ---: | ---: |
| First two draws | 459/518 | 1/82 | 252/518 | 84/600 |
| Third draw | 221/256 | 0/44 | 122/256 | 46/300 |
| New scenes | 75/88 | 1/12 | 41/88 | 15/100 |

The episode reader uses observations through each query. Adjacent scoring compares two decisions with a shared prior. The separate eight-photo test below gives the readers the same photographs and changes their history budget. Its rates need not match those above.

| Eight matched photos | Successes detected | False positives | Balanced accuracy | Both calls right |
| --- | ---: | ---: | ---: | ---: |
| Task-trained history | 466/518 | 4/82 | 0.925 | 235/518 |
| All required answers | 338/518 | 4/82 | 0.802 | 242/518 |
| Robometer 4B | 440/518 | 16/82 | 0.827 | 9/518 |
| RoboProgress 4B | 370/518 | 2/82 | 0.845 | 19/518 |
| RoboReward 4B | 19/518 | 1/82 | 0.512 | 8/518 |

![The stop decision, ranking an adjacent pair, and getting both decisions right](figures/readers.png)

Separately, Qwen3-VL-8B made 5,669 errors across 30,773 real visual questions at step 8. The task-trained committee made 863. We rechecked all 83,457 question inputs against the archives. The committee has access to task supervision and previous imagery.

**Longer video check.** RoboReward-R1 used up to 33 images. All 600 pairs across 6 blocks yielded two valid grades. It recognized 141/518 successful stops and accepted 1/82 failures. It rejected the preceding frame and accepted the final frame on 13 of 518 successes. This input budget differs from the eight-photo test. These task-specific results do not establish a general model ranking.

[Public checkpoints, matched counts, calibration and resolution tests](numbers/external.json)

### Does combining the readers help?

Each cell reports stop balanced accuracy / adjacent pairs correct / false positives on failed stops. The last column tests improvement over both components overall and on the two transfer policies. The stops-only test uses balanced accuracy. The joint test requires better adjacent decisions without additional false alarms.

| Panel | Calibration loss | RoboProgress | Local | Combined | Both groups pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| First two draws | Stops | 0.950 / 1 / 5 | 0.924 / 248 / 2 | 0.958 / 35 / 4 | Yes |
| First two draws | Stops and predecessors | 0.842 / 20 / 2 | 0.889 / 247 / 2 | 0.899 / 244 / 1 | No |
| Third draw | Stops | 0.975 / 1 / 1 | 0.918 / 129 / 1 | 0.965 / 21 / 1 | No |
| Third draw | Stops and predecessors | 0.850 / 7 / 0 | 0.881 / 124 / 1 | 0.912 / 124 / 0 | No |
| New scenes | Stops | 0.930 / 1 / 1 | 0.938 / 44 / 0 | 0.930 / 6 / 1 | No |
| New scenes | Stops and predecessors | 0.852 / 1 / 0 | 0.881 / 43 / 0 | 0.898 / 43 / 0 | No |

The fitted combinations use new decision rules. We require strict improvement in the counts. The combined and local readers tied on adjacent decisions in both follow-ups. The combined reader made one fewer false stop on the repeat. [All three losses and exact counts](numbers/terminal.json)

## Verification

Run from this directory with Python 3.10 or newer. The first two commands need only the standard library.

```bash
python -I verify.py
python -I test_results.py
```

For paired motion uncertainty install NumPy. The figures additionally use Matplotlib. The checked-in PNGs were rendered with Matplotlib 3.10.3.

```bash
python uncertainty.py
python figures.py --out rebuilt
```

The checks cover digests, counts, pooled motion estimates, contrast signs, tied-rank AP, Brier scores, screen outcomes, adjacent decisions and paired comparisons. The public release contains aggregate values only. It cannot rerun the policies, re-fit the readers or replace independent annotation of generated content. The file hashes normalize CRLF in text.
