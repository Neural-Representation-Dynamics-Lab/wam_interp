# What does the forecast add after we know the plan?

Two practical questions motivate this extension. Can we tell where the hand will move? Can we tell which requirement will change? Both questions have an observable answer in a simulator. The second asks whether information in the video predicts execution. It cannot establish the truth of the video’s contents or whether the policy relied on them.

## Study population

We fixed these replication analyses before collecting the [600 new episodes](METHODS.md). We used the same ten tasks, six physical starts per task, five policies and two appearances for both. The 600 episodes are 60 matched sets of ten executions. Results on the earlier 100 episodes are software checks shared with the [previous E6 study](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/pull/52). We keep the ordinary video forecasts from FastWAM Optional IDM, OpenWAM and LingBot-VA distinct from the diagnostic visualizations of Faster-WAM and Long-WAM. A diagnostic decode can be predictive even if the policy never saw that decoded image.

The new episodes come from the same simulator family and the same ten commands. Uncertainty about these starts differs from uncertainty about a new task suite. The resampling unit is a physical start, preserving all policies, appearances and times. We drew six starts with replacement in each task, 10,000 times. For a statistic that becomes undefined in a resample, we recorded its availability and suppressed intervals with insufficient support.

## Changes in a task requirement

**Prediction target.** For each individual requirement, compare the simulator truth at replan time with its value eight commands later. Count either direction as a change. Exclude the first retained replan because the estimator needs a history. We used a separate input preparation step that has access to the truth at issuance. Predictions precede the join to the later outcomes. They never use whether the plan will run to completion.

| Execution after the replan | Convention |
|---|---|
| Full native chunk | Read the observed truth at +8. This matches the fitting population. |
| Shorter chunk, +8 still reached | Read the observed truth at +8. |
| Success before +8 | Hold the first successful predicate values through +8. No synthetic image is added. |
| Failure with fewer than eight commands remaining | Censor the question and report the count. |

The primary endpoint includes the first three cases. We also report reached +8 only, full chunks only, the absorbed events separately and a diagnostic that counts any transition within the observed window. For example, briefly meeting a condition and losing it before +8 can count in the diagnostic while leaving the endpoint unchanged.

**Frozen prediction functions.** We reused the prior estimator files with SHA-256 commitment `47670d22ab428abe06aea81e1bb416c9641a1b9e27adf4783ab61cdcec844e1a`. No data from the new starts enter fitting, feature selection or calibration. There were four training configurations for each of ten omitted tasks. The original training pool contained FastWAM, Faster-WAM and Long-WAM. For each of these we also omitted the policy being scored. The fourth configuration omitted only the target task. OpenWAM and LingBot-VA were absent from the fitting pool for these change predictors. This statement does not imply they were absent from training for every upstream visual model.

| Estimate | Information added |
|---|---|
| No change | Constant zero risk |
| State | Current simulator and visual evidence, robot history, opening scores and current requirement state |
| Plan | State inputs plus the 8 × 7 issued action values, their full mean and two half means |
| Motion | Plan inputs plus the forecast hand displacement at +4 and +8 |
| Other or queried condition | Motion inputs plus future scores for either requirement alone |
| All | Motion inputs plus both sets of future scores |

The primary comparison uses the previous histogram gradient-boosted trees (100 steps, maximum depth 3, learning rate 0.05, L2 penalty 1, seed 8341). Standardized logistic regression with regularization parameter 0.1 is a sensitivity check. The scores for each requirement come from the **older frozen visual reader**. The new supervised reader plays no part in this prediction comparison. This separates changes in the ability to predict execution from changes in the ability to read a picture.

We compare average precision (AP) and Brier loss on the same eligible query rows. The latter is the mean squared error of the predicted probability. Positive AP change and negative Brier change favor the extra video scores. A consistent replication requires both improvements for **each** of the two held-out policies. The pooled comparison alone cannot pass that test. AP depends on the frequency of events, so compare methods within a panel. The paired resamples hold fitted predictors fixed. Leave-one-task-out ranges show how much individual tasks matter. Ranks within a panel cannot be reconstructed from a rounded AP or summed across groups.

### Which condition changed?

Keep plans for tasks with two requirements where both are false at issuance and exactly one becomes true by the endpoint. Compare the two change risks within the same plan. The robot, command sequence, hand trajectory, current image, instruction and prediction horizon are therefore identical. Score one for correctly ranking the changed condition, half for a tie. We also give each possible changed requirement equal weight within tasks where both occur, then average over those tasks. A task with only one observed change order cannot enter this balanced comparison. The in-sample majority direction is an oracle reference.

Two further checks exchange the future-feature blocks of the two requirements or exchange +4 and +8 scores before feature construction. The motion inputs stay fixed. These are interventions on a fitted predictor. They do not intervene on the robot. All results beyond the designated comparisons are exploratory.

## Projected hand movement

We kept all complete intervals after the first retained replan and sampled the hand position at offsets +4 and +8. The unit of error is a pixel on a 128 × 128 front view after projection of the simulator coordinates. We compared the projected execution against [CoTracker3 offline](https://github.com/facebookresearch/co-tracker/tree/82e02e8029753ad4ef13cf06be7f4fc5facdda4d) with [pinned weights](https://huggingface.co/facebook/cotracker3/tree/bf55ea50d4390e1820a267f131cd6587240fb2c5) and the earlier local displacement network. Both use the projected hand at issuance. The local network compares that crop with each later image. We measured their errors on camera images, codec reconstructions and forecast images separately.

**References.** For each policy, appearance and task, we reused two trajectories at other initial states from the previous study (repetition 1, slots 1 and 2). The state lookup takes hand motion from a matching earlier state. The fitted extrapolator learns a linear displacement rule on the same donors using position changes over one, two, four and eight commands. Neither sees how the current execution turned out. Holding position and carrying forward the previous command’s velocity provide simpler references.

We average Euclidean error over the two offsets, over intervals within an episode, over episodes within a task and finally over tasks. Gain is reference error minus forecast error. Positive scores favor the forecast. This calculation gives each task equal weight. It differs from the question-weighted AP calculation above.

**Reproduction and a correction.** The first attempt to score the new trajectories stopped before writing results. The old helper required the reference and query to have the same repetition number. That was true in the earlier check. Our design calls for repetition 1 donors and repetition 3 queries on new starts. We made this explicit, requiring donors from slots 1 and 2, the scheduled random seeds, identical policy, suite and base task, and different initial states. The appearance condition (standard or perturbed) is matched. On the perturbed suite the individual visual settings can differ across starts. We kept the original object ordering, coordinate projection, donor search and error definitions. Neither the simulator episodes nor the pairing plan changed.

We then reran all 100 historical episodes through the corrected path and compared the decompressed records byte for byte. The records were identical, including the 37,815 comparisons to the earlier coordinate error table (15 quantities in each of 2,521 windows), with zero maximum difference. The [replay audit](numbers/motion-replay.json) records the original implementation. The [replication audit](numbers/motion-replication.json) gives the two driver digests, the new analysis digest and the cross-repetition checks. These are local source fingerprints. The aggregate release verifies the totals and the reported comparison without access to the private recordings.

**Selection check.** An interval passes the old quality filter if tracking the real hand errs by at most two pixels at both offsets. We report the unfiltered result first. To understand the difference, we compare retained windows with all windows on the same episodes, restricting to episodes with at least one retained window. The effect on the reported gain is the change in reference error minus the change in forecast error. This diagnostic requires the realized trajectory.

**Timing checks.** We exchange the two predicted hand displacements while leaving their origin and set of values unchanged. We also repeat +4 at both times and repeat +8 at both times. For episodes containing two or more eligible windows, we circularly shift predictions by one replan in both directions and average the resulting errors. This keeps each episode’s distribution of predicted motion but breaks the match to its current state and plan. A shifted estimate can use later information, so it serves only as a diagnostic. Finally we split intervals by whether any required condition actually changed by +8. This split is based on simulator truth.

The point tracker and the local network can disagree about the same video. Agreement with the projected hand after a replan does not establish pixel-level correctness of a full imagined trajectory or the causal role of that video.

## Can a forecast identify which execution will change?

We also fixed a paired diagnostic before collecting the 600 episodes. For each physical start we compared the base and perturbed runs with the same policy, task, seed, elapsed command index and queried requirement. We used only complete eight-command windows after the first planning call in both runs. The full vector of simulator conditions had to be equal at that call, with the queried condition false. We counted unmatched windows, mismatched starting conditions and queries already true separately. A match on initial state and elapsed time does not force the robots to occupy identical positions after earlier actions.

On pairs where **only one** execution made the requirement true at +8, we asked which run had the higher visual score. A correct ordering earns one point and an equal score half a point. Our main paired difference compares the forecast score with the score from the live camera at issuance. A positive value means the forecast better identifies the changing side of these already-discordant pairs. It does not measure the rate of change, the effect of appearance or the model's causal use of imagination.

We show the other task requirement when available, the forecast opening, its subsequent score change, the actual camera endpoint and its reconstruction. We include a rule that always chooses the base condition. We repeat the ranking with the fixed predictors of change, including the comparison between the full model and the one limited to hand motion after seeing the plan. Eligibility uses the outcomes only after the predictors have been evaluated. We also compare the count of correct binary answers before and after exchanging the two forecast estimates across **all** eligible pairs. Agreeing outcomes cannot affect that difference.

The denominator counts comparisons. Percentile intervals resample the six physical starts inside each of ten tasks 10,000 times and preserve each pair. We also report task resampling and the range after omitting one task. A resample with no eligible comparison has no estimate. Intervals are withheld when fewer than 95% of draws contribute. A handful of discordant pairs cannot support a general model ranking. In the JSON the five bins represent values −1, −½, 0, ½ and 1. The first two can occur only for paired differences.

The local protocol hash is `225d35a47c4a23b8ae9c50139e3e66678801bb689b35a440497eb51cd8962dbf`. We did not publicly preregister this check.

## Would the usual task order or time explain the effect?

The answer to “which requirement comes next?” was nearly constant within several tasks. This prompted a **post hoc** comparison on the same frozen predictions and 600 episodes. We compared *different physical starts* with the same policy, suite, base task, requirement, elapsed command index and complete vector of requirement truths at the current planning instant. This leaves at most six starts in each group. The previous comparison instead matches the **same** start across appearances. Neither test fixes the issued commands.

Begin with full native chunks. A group is informative only if some starts change by +8 and others stay the same. Compare every changing start in that group with every stable one. The correct ranking puts the changing start first. Give ties half credit. Each of the 749 comparisons counts equally. Treating them as independent trials would understate uncertainty. In each of 10,000 draws we resampled starts within tasks as before. The weight of a pair is the product of the numbers of times its two starts appear. No start is ever compared to itself.

Among 30,491 questions, 382 changed. We could match 289 changes to at least one non-change at that same clock. Only 194 of 9,671 groups supplied comparisons. The other changes and 9,477 uninformative groups do not enter the ordering percentages. All 60 starts and 10 tasks contributed. The table compares the two earlier predictors with identical non-video inputs. The Motion column already includes the displacement measured in the forecast. All adds the two sets of future requirement scores.

| Sample | Matched changes / all changes | Pairs | Motion | All | Paired 95% interval for gain in percentage points |
|---|---:|---:|---:|---:|---:|
| FastWAM IDM | 66/88 | 187 | 80.75% | 89.30% | [−3.01, 19.33] |
| OpenWAM | 64/92 | 187 | 79.14% | 88.24% | [0.00, 18.58] |
| LingBot-VA | 43/56 | 102 | 67.65% | 92.16% | [7.07, 40.58] |
| Faster-WAM | 48/58 | 110 | 75.45% | 81.82% | [−9.09, 24.42] |
| Long-WAM IDM | 68/88 | 163 | 87.12% | 93.25% | [−5.11, 16.91] |
| OpenWAM and LingBot-VA | 107/148 | 289 | 75.09% | 89.62% | [5.02, 23.46] |
| Base | 140/203 | 360 | 81.67% | 89.17% | [−0.34, 15.63] |
| Variants | 149/179 | 389 | 76.86% | 89.20% | [4.39, 20.08] |
| **All** | **289/382** | **749** | **79.17%** | **89.19%** | **[4.38, 15.83]** |

Of 749 comparisons, both predictors ranked 542 correctly and 30 incorrectly. Added requirement scores fixed 126 and lost 51, a net **75/749**. There were no ties for these two predictors. Giving each informative group equal weight yields a gain of 9.48 points. Leaving one task out yields gains from 6.06 to 11.58 points. Including eligible short chunks under the original endpoint convention gives 1,403 comparisons and a 9.91 point gain [5.98, 13.69].

Using only the queried requirement's future scores in addition to Motion gave 88.92%. The other requirement's scores gave 79.17%. Exchanging the scores of the two requirements gave 69.16%. Exchanging the two future times gave 79.84%. These observations make **the shared clock and usual requirement order insufficient as the sole explanation** of the ordering difference. They leave many other differences across starts, including commands, geometry, the exact variant and policy progress. The comparison does not identify a mechanism in the policy.

### Checking the rank calculations

The [aggregate record](numbers/clock-matched.json) contains loss/tie/win tables, with the full predictor on the rows and the comparator on the columns. It also gives rank blocks for the full and motion predictors **on all questions in the indicated population**, before restricting to comparable starts. Each block ends after a complete group of equal scores. For each such group, multiply the number of new positives by precision through the end of the group. The sum of those products divided by total positives gives AP. Summing squared predicted probabilities, subtracting twice the sum on positives and adding the number of positives gives the numerator of Brier loss.

For example, the highest-scored 305 of 30,491 complete-chunk questions contained 198 of the 382 changes using the full score versus 88 with Motion. This describes sorting a completed dataset. It gives no online threshold or automatic verdict for an imagined episode. [verify_conditional.py](verify_conditional.py) recomputes both metrics, checks the bounds implied by the block counts and checks the paired tables across the two suites and five policies. The observations underlying the rank blocks and the resampled intervals are private.

### How much can we check using counts alone?

For the primary +8 endpoint, suppose we discard all scores, their moments, the areas and even the order inside each block. Would the counts still tell us which method had higher AP? The answer is **yes for each of the five policies**. This is an arithmetic check added after seeing the results. It uses the same observations.

Take the questions sorted by each method. We keep only block sizes and the number of changes per block. Imagine ordering every block as badly as possible for All and as well as possible for Motion. With these allowances, even the smallest possible advantage on the pooled held-out policies is at least **0.1347 AP**. On the variant subset pooled across all five, the counts are too coarse to establish the sign.

| Population | All, minimum AP | Motion, maximum AP | Minimum AP gain |
|---|---:|---:|---:|
| Two held-out policies | 0.5309 | 0.3963 | +0.1347 |
| OpenWAM | 0.5916 | 0.4288 | +0.1629 |
| LingBot-VA | 0.4639 | 0.3443 | +0.1197 |
| FastWAM Optional IDM | 0.3867 | 0.3129 | +0.0738 |
| Faster-WAM | 0.3771 | 0.3728 | +0.0043 |
| Long-WAM IDM | 0.5525 | 0.3823 | +0.1703 |
| All five | 0.4586 | 0.3628 | +0.0959 |
| All five, ordinary | 0.6055 | 0.4266 | +0.1790 |
| All five, variants | 0.2963 | 0.3105 | -0.0141 |

For a block of *m* questions with *k* changes, let *n* and *p* be the totals before the block. The least favorable order places all unchanged questions first, followed by the changes at distinct scores. The *j*th change then contributes precision (*p* + *j*) / (*n* + *m* − *k* + *j*). Even if a tie contains that change, precision cannot be lower. The most favorable order puts the *k* changes first in a single tie. Each then contributes (*p* + *k*) / (*n* + *k*). Block boundaries keep whole ties together. Sum the contributions and divide by the total number of changes.

Run `python -B -S verify_conditional.py` to check the table. The calculation uses exact fractions and rounds each limit outward, including the difference before rounding either term. These bounds concern the observed sample under arbitrary within-block orders. They do not address sampling uncertainty, unobserved tasks or whether the original counts faithfully represent the private clips. The paired intervals in the [main results](RESULTS.md) answer a separate question about resampling starts.
