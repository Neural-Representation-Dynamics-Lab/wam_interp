# What did a forecast tell us about the next eight commands?

A forecast helped rank **which near-term requirement would change** in execution. A much harder question was whether a picture showed **the first instant a whole task was complete**. A score was higher on the last frame of 487 of 506 successful runs. The same reader answered both “not yet” and “done” correctly on only 217.

We measured both outcomes on **600 new executions**. Six starts for each of ten LIBERO tasks gave 60 distinct physical initial states. Every state appeared under five policies and two visual conditions. One run used the ordinary scene. One used a matched camera, background or lighting change from LIBERO-Plus. These are selected variants of familiar tasks. The 60 matched starts are the independent units for this analysis.

- [Change and hand-motion tests](PREDICTION.md) reuse the previous E6 predictors. They use the current simulator state where specified and test whether additional forecast measurements predict execution.
- [Goal readers](METHODS.md) use images and questions to estimate the task requirements. The new three-model reader is trained separately from the earlier E6 predictors. Its main comparison uses the two streams for which the simulator supplies an answer.
- [Pretrained models](READERS.md) have different objectives and access to different numbers of images. We report the models' outputs on tasks for which an independent answer exists. The external studies use previously released annotations.

Unless indicated otherwise, intervals are 95% percentile intervals from 10,000 paired resamples of six physical starts within each task. We keep policies, appearances, time points and both scoring methods together. These intervals condition on the fitted models and the ten tasks. The different analyses on these episodes are dependent.

## 1. A test on two policies left out of predictor fitting

At a replan the **Motion** predictor knows the current state, the issued commands and estimates of where the forecast hand will go. **All** also gets visual scores for the task requirements at two future instants. Both predict whether a given requirement's simulator truth will change by +8. This is a ranking and probability task with few positives. Higher average precision (AP) and lower Brier loss are better. The first retained plan in each run supplies history and does not enter this comparison.

![Forecast gains by policy](figures/forecast-gains.png)

| Policy | Changes / questions | AP Motion → All | Paired interval for AP gain | Brier Motion → All |
|---|---:|---:|---:|---:|
| OpenWAM | 164/6,540 | 0.3035 → 0.7158 | [0.3368, 0.4859] | 0.0225 → 0.0148 |
| LingBot-VA | 107/5,052 | 0.2190 → 0.6012 | [0.3009, 0.4633] | 0.0193 → 0.0135 |
| **Two held-out policies** | **271/11,592** | **0.2621 → 0.6659** | **[0.3478, 0.4587]** | **0.0211 → 0.0142** |
| FastWAM Optional IDM | 158/7,368 | 0.1873 → 0.5142 | [0.2451, 0.4239] | 0.0199 → 0.0138 |
| Faster-WAM¹ | 89/5,034 | 0.2593 → 0.5089 | [0.1893, 0.3203] | 0.0158 → 0.0115 |
| Long-WAM IDM¹ | 163/7,310 | 0.2647 → 0.6805 | [0.3646, 0.4607] | 0.0205 → 0.0149 |
| **All five** | **681/31,304** | **0.2391 → 0.5885** | **[0.3111, 0.3892]** | **0.0198 → 0.0139** |

¹ Faster-WAM and Long-WAM have diagnostic decodes. The other three provide ordinary video forecasts. Success as a predictor does not imply the action policy saw or used the decoded picture. The two held-out policies were absent from the training pool for these **change predictors**. This does not establish absence from every upstream visual model.

**Both held-out policies met the replication criterion.** AP rose and Brier loss fell separately on each. The Brier differences were negative with paired intervals [−0.0091, −0.0064] on OpenWAM and [−0.0073, −0.0043] on LingBot-VA. On their ordinary scenes AP rose from 0.3174 to 0.7807. On their variants it rose from 0.2150 to 0.5454. Event frequencies differ, so these between-panel AP levels cannot measure a causal effect of changing the scene.

**An audit using only counts.** Grouping the ranked questions into coarse blocks hides their exact order. Even allowing the worst ordering within every block for All and the best for Motion, the AP advantage on these held-out policies together is at least 0.1347. The [calculation and its limits](PREDICTION.md#how-much-can-we-check-using-counts-alone) use no individual predictions. This bound describes these observations.

**Early termination did not explain the gain.** The primary population includes 556 questions carried forward after an early success, 291 of which changed. A further 257 reached +8 without executing the whole native chunk. Restricting the comparison to full chunks leaves 382 changes among 30,491 questions. AP rose from 0.2355 to 0.6029. Including every observed +8 endpoint but no carried-forward outcomes gave 0.2283 to 0.5811. [Numbers and audit](numbers/prediction-new.json)

### Do the scores tell us something specific?

- **Which requirement?** In the pooled analysis the forecast score for the queried requirement alone raised AP from 0.2391 to 0.5837. Adding only the other requirement's scores gave 0.2407. Swapping the two requirements' future scores inside the trained predictor gave 0.0414. Swapping the two future times gave 0.3641. This changes a predictor, without intervening on the policy.
- **Which of two requirements changes first?** From plans with both initially false and exactly one becoming true, All picked the right one on 314/327. But an in-sample majority for each task picked 318/327. Both orders were observed on just four tasks. When weighting both orders equally on those tasks, All earned 86.6% and Motion 80.2%. Only 1,939 of 10,000 resamples supported the balanced comparison. We withhold its interval.
- **Same starting scene, different appearance.** Of 7,761 pairs with matched clocks and initially identical requirement states, 146 differed in whether the requirement became true. The continuous margin from the newly locked image reader picked the changing side on 135/146, compared with 89/146 for the opening camera score. The gain was 31.51 points [25.00, 38.06]. Always choosing the ordinary scene scored 114/146. The forecast gained 14.38 points [6.59, 22.76] against that rule. This comparison measures whether the scores distinguish outcomes that differ. It cannot estimate how often a scene change alters behavior. [Matched outcomes](numbers/matched.json)
- **Same clock and suite, different starts.** In a post hoc analysis of complete plans, All earned 668/749 ordering points compared with 593/749 for Motion. Within each comparison the policy, suite, task, clock and vector of starting requirement truths agreed. The gain was 10.01 points [4.38, 15.83]. Exact commands, physical positions and individual perturbations may still differ. [Details and selection limits](PREDICTION.md#would-the-usual-task-order-or-time-explain-the-effect)

## 2. Forecast hand motion

We projected the hand onto a 128 × 128 view at +4 and +8 after each eligible replan. This tests two instants of the current forecast. It does not compare the first plan of a long episode with subsequent replanned behavior. Lower mean distance in pixels is better. The reference column uses hand motion from a similar state in an earlier trajectory, and the fitted column extrapolates from recent motion using the same donors. We score against the simulator projection throughout this table.

| Policy | State lookup | Fitted history | Dedicated hand reader | Gain over lookup and paired interval | CoTracker on forecast |
|---|---:|---:|---:|---:|---:|
| FastWAM Optional IDM | 2.058 | 1.704 | 1.110 | 0.947 [0.787, 1.127] | 2.216 |
| OpenWAM | 1.902 | 1.675 | 0.900 | 1.002 [0.871, 1.167] | 2.308 |
| LingBot-VA | 2.640 | 1.340 | 1.078 | 1.563 [1.371, 1.763] | 2.224 |
| Faster-WAM | 2.451 | 1.687 | 1.201 | 1.250 [1.031, 1.486] | 2.199 |
| Long-WAM IDM | 2.202 | 1.548 | 0.911 | 1.292 [1.122, 1.464] | 2.309 |
| **All** | **2.251** | **1.591** | **1.040** | **1.211 [1.097, 1.326]** | **2.251** |

The dedicated reader saved 0.551 pixels [0.473, 0.626] compared with the fitted history model. Its error rose from 0.415 pixels on actual photographs to 0.421 after codec reconstruction and 1.040 on forecasts. Both the reader and the forecast can contribute error.

**Time matters.** Reversing the two predicted displacements raised error by 2.892 pixels [2.785, 2.999]. The correct order was closer on 14,644 of 15,832 windows (92.5%), with no ties. Shifting predictions one planning interval forward and backward within each episode increased error by 4.339 [4.185, 4.491] on average. The gain over lookup was 1.154 pixels on the 382 windows with a requirement change and 1.202 on the 15,450 stable windows. This remains a hand-motion measurement. It cannot establish that a robot completed a manipulation. [Motion data](numbers/motion-replication.json)

### Why the interval filter matters

![Motion errors before and after selecting easy tracking intervals](figures/motion-filter.png)

CoTracker's error on the forecast was 1.411 pixels when we treated its own tracking of the real video as truth. It rose to 2.251 against the simulator projection, a gap of 0.840 [0.796, 0.884]. Even on real photographs the tracker missed the projection by 2.020 pixels on average.

Requiring at most two pixels of tracking error on **both real frames** retained 10,845 of 15,832 windows (68.5%). All 600 episodes were still represented. The gain over lookup went from −0.0003 to +0.9724 pixels. Forecast error fell by 0.9631 pixels on the retained windows while lookup error rose by 0.0097. The filter changed the gain by +0.9727 [0.9261, 1.0198] for CoTracker and −0.0135 [−0.0434, 0.0159] for the dedicated hand reader. The filter selects on an outcome of tracking the real execution that is unavailable when the robot issues a plan.

**What happened on the excluded windows?** We went back to the same five-policy records and scored those windows separately. On them, CoTracker missed the projected hand by 3.850 px on average, while the lookup missed by 2.202 px. The dedicated reader still beat lookup by 1.213 px. The reversal depends on how we read the forecast. A poor CoTracker match alone cannot tell us whether the forecast was wrong.

| Windows | Count | Episodes represented | Lookup error (px) | CoTracker error (px) | CoTracker gain (px) | Hand reader error (px) | Hand reader gain (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All eligible | 15,832 | 600 | 2.2508 | 2.2512 | −0.0003 | 1.0399 | +1.2109 |
| Retained | 10,845 | 600 | 2.2605 | 1.2881 | +0.9724 | 1.0631 | +1.1974 |
| Excluded | 4,987 | 596 | 2.2019 | 3.8496 | −1.6477 | 0.9887 | +1.2132 |

Gain equals lookup error minus forecast error before rounding. This descriptive follow-up averages the two offsets, then windows within each episode, episodes within each task, and finally the ten tasks equally. Four episodes had no excluded windows. Episodes can appear in both subsets, so weighting their means by window counts will not recover the overall mean. [Task means and support](numbers/interval-split.json) · [Aggregation and checks](interval_audit.py)

### Does the policy match its forecast more closely on variants?

![Motion error and difference in advantage across appearances](figures/appearance.png)

The dedicated hand reader's forecast error **increased** on the variants, from 0.687 to 1.393 pixels. The state lookup got worse by more. The forecast therefore gained **more** over lookup but **less** over fitted motion. This baseline dependence motivated a post hoc check pairing the same planning instants across runs from the same start.

| Measurement | Standard | Variant | Variant − standard, full episodes | Paired times only, variant − standard |
|---|---:|---:|---:|---:|
| Dedicated reader, forecast | 0.687 | 1.393 | +0.705 [0.594, 0.828] | +0.650 [0.534, 0.784] |
| Dedicated reader, real photos | 0.357 | 0.473 | +0.116 [0.072, 0.161] | +0.103 [0.066, 0.140] |
| Forecast with CoTracker | 2.291 | 2.211 | −0.079 [−0.192, 0.037] | +0.023 [−0.086, 0.141] |
| State lookup | 1.683 | 2.818 | +1.135 [0.891, 1.395] | +0.833 [0.644, 1.046] |
| Fitted history | 1.586 | 1.596 | +0.011 [−0.054, 0.074] | +0.031 [−0.038, 0.100] |
| Advantage over lookup | 0.996 | 1.426 | +0.430 [0.201, 0.667] | +0.182 [−0.031, 0.406] |
| Advantage over fitted history | 0.898 | 0.204 | −0.695 [−0.838, −0.555] | −0.620 [−0.768, −0.476] |

The full comparison uses 6,069 standard and 9,763 variant windows. Matching the command index within each policy and start leaves 5,951 windows on each side, covering all 300 pairs. In each analysis we average windows within episodes first. The ratio of mean dedicated forecast error to mean projected travel rose from 0.112 to 0.296, and from 0.112 to 0.262 on common times. Different cameras can change projection. Changes in policy behavior, visibility and reader error remain mixed. We find no consistent evidence of closer absolute alignment on the selected variants. [Appearance data](numbers/appearance.json)

## 3. Can an automatic reader replace the simulator's answers?

For each complete observation at +8 the reader evaluated one or two requirements, such as whether a specific object was in a basket. **Real** denotes the executed camera image. **Codec** denotes reconstruction of that same image with the policy's video codec. Both have verifiable outcomes. **Forecast** compares the generated image's reading with what subsequently happened, even if the image accurately depicted something different. The locked reader uses the equal average of v06, v23 and v24 selected on development. None of the 31,631 paired control questions had a recorded exact training-image overlap.

![Condition accuracy and exact task decisions](figures/goal-checks.png)

| Policy | Base success /60 | Variant success /60 | Questions per view | Real errors | Codec errors | Forecast disagreements | Passed / supported cells | Exact completion pairs / successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FastWAM Optional IDM | 60 | 42 | 7,465 | 123 | 122 | 164 | 10/16 | 48/102 |
| OpenWAM | 60 | 49 | 6,629 | 247 | 247 | 225 | 10/17 | 52/109 |
| LingBot-VA | 57 | 41 | 5,096 | 213 | 219 | 219 | 5/9 | 36/98 |
| Faster-WAM | 59 | 34 | 5,046 | 176 | 177 | 211 | 5/9 | 44/93 |
| Long-WAM IDM | 60 | 44 | 7,395 | 223 | 220 | 244 | 13/20 | 37/104 |
| **All** | **296/300** | **210/300** | **31,631** | **982** | **985** | **1,063** | **43/71** | **217/506** |

**The main supervised comparison did not beat the prior vote.** On 63,262 calls across the two control streams, the locked reader missed 1,967 (3.11%). The prior two-of-three vote missed 1,740 (2.75%). The new reader corrected 796 decisions and lost 1,023. Accuracy changed by −0.36 percentage points [−1.17, +0.62]. Equal weighting of starts gave −0.47 [−1.15, +0.34]. Resampling tasks instead gave −0.36 [−1.32, +0.77] on the original scale. The single-image v01 baseline had 2,939 errors, so the locked reader did improve on v01 by 1.54 points [0.55, 2.74]. The earlier committee had 1,839 errors.

| Rule | Camera false positives / misses | Codec false positives / misses | Answered /63,262 | Earlier support rule | Stronger support rule |
|---|---:|---:|---:|---:|---:|
| Previous committee | 341 / 570 | 346 / 582 | 63,262 | 66/105 | 44/71 |
| Previous two-of-three | 322 / 545 | 320 / 553 | 63,262 | 67/105 | 45/71 |
| Single photograph, v01 | 846 / 626 | 845 / 622 | 63,262 | 51/105 | 41/71 |
| Locked | 443 / 539 | 438 / 547 | 63,262 | 57/105 | 43/71 |
| Locked, can abstain | 117 / 207 | 133 / 207 | 59,391 | 47/82 | 40/64 |

The last two columns count passed cells among those with enough evidence. Each cell fixes a policy, appearance, task and requirement. We require a false positive rate at most 2% and balanced accuracy at least 85% on **both** controls. The [stronger rule](METHODS.md) requires positives and negatives on multiple starts and at least 50 negatives. Of 190 cells, 43 passed, 28 failed and 119 had too little evidence. In that last group, 58 had no positives, a further 27 had too few negatives, and 34 lacked two distinct starts in at least one class. The prior vote and the locked reader passed the same 36 cells. Their passing sets differed by nine and seven cells respectively. If eligibility was decided without the current start, only 5,691/31,631 questions remained eligible for the locked reader, down from 6,997 using all starts.

### Why 96.9% camera accuracy can coexist with poor change detection

Only 382 of the 31,631 questions changed from the state at the beginning of the plan. Of those, 366 became true and 16 became false. To isolate the endpoint reader, give it the true opening state. It detected 289 changes on real images but also signaled 889 changes that did not occur. Precision among these calls was **24.53%**. Retaining the opening simulator state incurs only 382 errors while missing every change.

Abstention reduced camera errors to 324 among 29,679 answers. Counting every omitted question wrong or right gives a range of 92.80% to 98.98% for whole-sample accuracy. It retained answers on 68.1% of true changes. It detected 213 changes with 277 false signals. Even on this subset only 43.47% of change calls were correct.

A detector can also fire a little too early. **This explains only a minority of the mistakes.** Of the 443 false positives, 26 were followed by a true condition within four commands, and three could not be resolved because observation ended. The fraction is bounded by 5.87% and 6.55%. Of 539 misses, 66 had been false within the preceding four commands, compared with 144 of 8,136 true positives, a difference of 10.47 points [6.36, 19.46]. [Timing definitions](TIMING.md) · [Event counts](numbers/timing-errors.json)

### What happens if we read the forecast instead?

The locked reader's forecast answer agreed with execution on 30,568/31,631 questions. It identified 247 actual changes, with 928 apparent changes that did not materialize. The comparison against the opening camera reading was +0.66 percentage points [0.28, 1.06] across all questions, +51.57 [45.73, 57.30] among actual changes and +0.04 [−0.31, 0.43] among stable questions. A privileged comparison to the true opening state gave **−2.15** points across all questions. Each statistic answers a different question about access to current information. [Reader and cell summaries](numbers/prospective.json)

## 4. Detecting the first successful command

A complete task requires every condition to hold simultaneously. The 16,432 observation windows include the initial calls excluded from the motion analysis. Only **39 of 506** successes landed exactly on a sampled +8 endpoint. The locked camera reader recognized 14 of those 39 with 78 false positive windows. The forecast reading anticipated 11, with 130 positives on windows when the simulator did not complete the task. Sampling only the regular grid misses most opportunities to check success.

We therefore evaluated the last two executed commands separately. On 506 successful episodes the locked task score increased 487 times (96.25%, interval 94.48–97.83%). It crossed the fixed threshold correctly on 217 (42.89%). On 245 pairs the answer stayed negative, on 42 it stayed positive, and on two it flipped the wrong way. Of the correct pairs, 212 had no earlier positive on the regular camera grid. On timeouts two of 94 episodes produced a positive on either of the last two frames.

### Could changing the threshold solve it?

Even a common cutoff chosen using the test answers could have classified both sides correctly on at most **225/506** successful episodes. A different cutoff for each task would raise this optimistic ceiling to 273. No such cutoff was deployed. The best admissible adjustment on development was zero. [Cutoff analysis](ONSET.md) · [Numerical scan](numbers/onset.json)

We also tested whether scores just rise continuously through the approach. Using a single photograph per call, the last transition on successful executions received 92.69% ordering credit versus 72.97% for earlier transitions in the same nine-frame clip. The difference was 19.72 points [16.69, 22.64]. Ties get half credit. The final rise was the largest only 47.83% of the time. On timeouts the corresponding ordering credits were 44.1% and 47.5%. These are clips selected relative to episode end. [Approach data](numbers/approach.json)

### Does learning the whole task help?

We compared the locked rule with a second-stage classifier chosen from 35 development alternatives. The extra model reads image-derived margins and motion features. The exact pair is counted on successes. Early alarms count episodes with any premature positive on the respective +8 grid. These are overlapping error types. [Development details](ONSET.md) · [All costs and effects](numbers/joint-completion.json)

| Rule | Exact pairs /506 | Positive at success /506 | Premature on previous step /506 | Early episodes, real /600 | Early episodes, codec /600 | Timeout alarms /94 |
|---|---:|---:|---:|---:|---:|---:|
| Single image | 193 | 217 | 27 | 26 | 28 | 3 |
| Locked | 217 | 259 | 44 | 27 | 26 | 2 |
| Recalibrated minimum | 219 | 253 | 36 | 21 | 19 | 2 |
| Joint | 243 | 337 | 100 | 33 | 28 | 2 |

The joint model corrected 57 pairs and lost 31 versus the locked rule, +5.14 points [1.93, 8.30]. The task-resampling interval was [−0.97, 11.52]. Early alarms increased in both streams and premature positives on the step before success rose from 44 to 100. **The joint model failed the improvement rule.** Its greater sensitivity came with additional incorrect calls. With the original reader abstaining on uncertain inputs, 123/506 pairs remained correct and 296 included an abstention.

## 5. What this lets us count for E12

Of the 300 paired executions, 210 succeeded on both appearances, 86 on the ordinary scene alone, none on the variant alone and four on neither. The policies use different replan schedules and time limits. This sample describes the observed executions, without a ranking claim about policy quality.

There are 506 successful executions and 94 timeouts. We have no verified answer to whether each imagined episode depicts **realistic completion** of the instruction. Either imagined-outcome bucket among the successes may contain 0–506 episodes, with the two counts summing to 506. For timeouts the corresponding bounds are 0–94 with a sum of 94. These bounds follow directly from the possible assignments. **All 600 imagined outcomes remain unresolved.** We did not issue hard labels or replace plausible imagination with actual execution. A correct score on a short camera clip, a plausible video and a faithful forecast of policy behavior are distinct properties.
