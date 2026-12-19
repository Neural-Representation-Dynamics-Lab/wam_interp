# Does a reader recognize success, or the way a recording ends?

Imagine a robot making progress right until its last command. Another robot gets stuck and the clock runs out. The amount of recent movement alone might tell us which outcome was recorded. The question matters for interpreting a high score on a collection of finished episodes.

We tested this in three ways. We changed the comparison from a timeout to the last *unsuccessful* instant of the same execution. We made a prediction from the two photographs without asking what the task was. We also checked whether the camera conventions in two releases agree with our training images. These tests diagnose the benchmark and the measurement. They cannot identify the internal mechanism of a policy or a video judge.

![Balanced accuracy at the end of an episode and on adjacent images, compared with the effect of aligning the camera](figures/stopping.png)

## Readers and clocks

All inputs are recorded front views, resized to 128 × 128. The time of the last frame depends on the outcome. We supply the images without any step number, success bit, ending reason, episode length or action. The scoring methods use the same [v23 visual network](METHODS.md) with frozen weights and the same 17 learned requirements. The pixel comparison needs no network.

- **Goal level** takes the smaller calibrated logit for the two requirements of the task. The book task has one requirement. Clip each logit to [−10, 10] before subtracting its original fitted offset.
- **Goal rise** subtracts the level four commands earlier from the current level. A rising score can precede contact. It need not mean the task is finished.
- **Pixel motion** averages absolute differences in red, green and blue at every pixel. It needs no instruction. It responds to illumination and camera motion as well as object and robot motion.
- **All heads** averages absolute changes over all 17 visual outputs, with no information about which requirements were requested. The visual weights were trained on this family of tasks.
- **Ending fit** combines level and rise by logistic regression on observed successes and timed-out endings with equal total weight per class. **Timing fit** replaces half the negative weight with the picture one command before each success. It still includes all timeouts. Both standardize features with the fitting weights, use total weight 600 and L2 regularization with C = 1.
- **Original v23** uses the original positive margin rule at zero. For the other methods, set the cutoff to the second-highest score on the 94 development timeouts. Only values strictly above the cutoff count. This allows one false alarm on those 94 observations. This choice alone gives no accuracy guarantee on another sample.

T marks the recorded end. On a success, T−1 and T differ in whether all requirements hold. Each query uses only the available past. For example, T−1 gets T−5 and T−1. Final balanced accuracy (BA) compares T on successes with T on timeouts. Adjacent BA compares T to T−1 on the successes alone. Each gives equal weight to positive and negative examples. A correct pair requires both answers to be correct. Early counts successful episodes with at least one yes among the four prior checks from T−4 through T−1. TP and FP are the numbers of successful and failed episodes respectively called complete at T.

## Development on the 600 earlier executions

The 506 successes and 94 timeouts inspired this analysis. We explored several lags, individual views and linear combinations on a subset of 200, then fitted the two rules and cutoffs on all 600. The figures here describe the fitting sample.

| Method | TP | FP | Final BA | Yes at T−1 | Exact | Adjacent BA | Early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original v23 | 215 | 2 | 70.18% | 35 | 183 | 67.79% | 38 |
| Goal level | 198 | 1 | 69.03% | 22 | 178 | 67.39% | 25 |
| Goal rise | 435 | 1 | 92.45% | 321 | 129 | 61.26% | 367 |
| Pixel motion | 47 | 1 | 54.11% | 63 | 1 | 48.42% | 71 |
| All heads | 250 | 1 | 74.17% | 153 | 107 | 59.58% | 181 |
| Ending fit | 459 | 1 | 94.82% | 316 | 151 | 64.13% | 347 |
| Timing fit | 335 | 1 | 82.57% | 131 | 211 | 70.16% | 138 |

On these data the ending fit gave 94.82% BA at the stop and fired one command early on 316 of 506 successes. The timing fit traded away 124 final detections but recovered the exact crossing on 60 more episodes. Both findings motivated keeping the adjacent control. [RoboStep](https://arxiv.org/abs/2611.39097) discusses how timing can become entangled with progress in training. Here the selection of the test images can itself create a cue.

## Fresh physical starts

The [new executions](HELD.md) were still unobserved when we froze this analysis. The two comparisons for this addendum are goal rise minus level and goal rise minus pixel motion, both on final BA. For each, we use paired 97.5% percentile intervals to account for the two comparisons. We also show what happens to adjacent accuracy. We group observations by physical start within task and separately resample entire tasks. Each interval uses 10,000 draws with seed 19122026. Task resampling measures sensitivity to the composition of a ten-task collection.

On the 200 new attempts we observed 168 successes and 32 timeouts. **Goal rise separated successful endings from timeouts. It was much less reliable one command earlier.**

| Method | TP | FP | Final BA | Yes at T−1 | Exact | Adjacent BA | Early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original v23 | 68 | 0 | 70.24% | 9 | 60 | 67.56% | 9 |
| Goal level | 63 | 0 | 68.75% | 8 | 56 | 66.37% | 8 |
| Goal rise | 155 | 0 | 96.13% | 108 | 49 | 63.99% | 117 |
| Pixel motion | 18 | 0 | 55.36% | 24 | 0 | 48.21% | 25 |
| All heads | 93 | 1 | 76.12% | 47 | 50 | 63.69% | 63 |
| Ending fit | 163 | 0 | 98.51% | 107 | 56 | 66.67% | 112 |
| Timing fit | 112 | 0 | 83.33% | 38 | 74 | 72.02% | 43 |

Goal rise improved final balanced accuracy over level by **27.38 percentage points** [23.89, 30.75] across starts and [18.15, 37.17] across tasks. Against pixel motion the gain was **40.77 points** [37.96, 43.48] and [33.33, 46.75]. Both comparisons were positive under both resampling schemes. Against the adjacent negatives the difference from level was −2.38 points [−5.11, 0.30] across starts and [−8.05, 2.63] across tasks. The same cutoff called 108/168 unfinished predecessors complete.

The classifier fitted to endings scored **98.51%** on final BA but only **66.67%** on adjacent BA. It gave the right answer at both instants in 56/168 successes. Training with adjacent negatives improved that count to 74, at the cost of detecting only 112 of 168 final positives. These last comparisons are descriptive. The 32 fresh timeouts are too few to meet the minimum of 50 negatives even if every one is answered correctly.

## A mismatch between two upright camera conventions

The [first transfer check](TRANSFER.md) kept the reported WorldFailBench orientation. The locked reader called only one of 1,200 endings positive and that one was a failure. After seeing this, we compared one successful example for each task with our local camera views. Even fixed parts of the environment such as drawers and the stove appeared on the opposite side. This motivated the following **retrospective diagnostic**. The reference orientation uses only the initial pictures. We retain both sets of results.

1. For each task, take the median RGB intensity at each pixel over the 30 ordinary initial pictures from our six development starts and five policies.
2. Compare every external opening with the reference for its task. Consider identity, a left–right flip, an up–down flip and both. Average absolute 8-bit RGB differences over pixels, then over trials within task, then over tasks.
3. Apply **one** transformation to every frame in a release. Keep the scores, questions and cutoffs fixed. Use the same CPU float32 implementation for both sides. Compare native-view binary decisions with the original GPU run.

| External material | Unchanged | Left–right | Up–down | Both | Openings individually favoring left–right |
|---|---:|---:|---:|---:|---:|
| WorldFailBench | 27.46 | 8.10 | 87.87 | 83.06 | 1,200/1,200 |
| Public LIBERO subset of RoboJudge-Train | 33.33 | 14.00 | 61.03 | 58.77 | 416/424 |

Both collections favored a left–right flip. This aligns photographs to the coordinates our reader learned. It says nothing about whether the original convention is correct for other systems. The three original readers made identical binary decisions on CPU and GPU for both opening and endpoint on all 1,624 unmodified inputs. Floating scores and ranks can still differ.

### WorldFailBench

The table keeps all 642 successes and 558 failures. Here the lag is four **recorded frames**. The last frame may precede physical success. The ordering score gives equal weight to 92 variants containing both outcomes. A tie on a success–failure comparison earns half a point. The pretrained evaluations and the local readings in [TRANSFER.md](TRANSFER.md) retain their original inputs. Only the local readers below received the alignment.

| Method | TP | FP | BA | Ordering | Aligned TP | Aligned FP | Aligned BA | Aligned ordering |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pixel motion | 180 | 20 | 62.23% | 76.86% | 180 | 20 | 62.23% | 76.86% |
| All heads | 72 | 4 | 55.25% | 82.26% | 307 | 5 | 73.46% | 89.59% |
| Original v23 | 0 | 1 | 49.91% | 50.20% | 255 | 35 | 66.72% | 85.19% |
| Goal level | 0 | 0 | 50.00% | 50.20% | 236 | 30 | 65.69% | 85.19% |
| Goal rise | 30 | 8 | 51.62% | 53.09% | 514 | 14 | 88.78% | 91.17% |
| Ending fit | 44 | 6 | 52.89% | 52.17% | 528 | 45 | 87.09% | 94.06% |
| Timing fit | 0 | 0 | 50.00% | 47.67% | 366 | 37 | 75.19% | 90.80% |
| Original v01 | 0 | 0 | 50.00% | 73.90% | 247 | 47 | 65.03% | 86.57% |
| Locked | 0 | 1 | 49.91% | 62.72% | 302 | 51 | 68.95% | 87.48% |

The goal rise improved by **37.16 points** in BA after alignment. Resampling the 50 groups linked by repeated videos within tasks gave [34.83, 39.33]. Resampling the five tasks gave [29.78, 44.52]. The corresponding changes for the original locked reader were +19.04 [16.49, 21.58] and [5.84, 32.38]. Pixel motion was unchanged on every trial. The aligned rise detected 514 successes but made **14/558 false alarms (2.51%)**, above the original 2% goal. A useful improvement can still fail a deployment criterion.

### How much can be ranked without the task?

On the same 1,718 comparisons, simple pixel change ordered 1,318 correctly. The all-head score ordered 1,414 correctly using unmodified images. The table reports the difference in **equal-variant** ordering between each native full-video judge's expected rating and each of these two unaligned references. Intervals are descriptive paired 95% intervals over connected groups, followed by sensitivity to drawing entire tasks. None of the judges received a reflected video.

| Whole-video reader | Ordering | Minus pixels, points [groups] | Whole tasks | Minus all heads, points [groups] | Whole tasks |
|---|---:|---:|---:|---:|---:|
| RoboReward | 86.96% | +10.10 [1.35, 19.25] | [−10.20, 30.43] | +4.70 [−3.27, 13.25] | [−14.69, 26.71] |
| Reward-R1 | 82.54% | +5.68 [−3.30, 15.57] | [−11.81, 22.97] | +0.28 [−8.03, 9.62] | [−16.88, 18.39] |
| RoboJudge | 83.77% | +6.91 [−1.88, 16.14] | [−14.47, 27.46] | +1.50 [−6.80, 10.30] | [−18.72, 21.74] |

The ordering scores partly hide different choices. For example, RoboJudge was right on 390 comparisons that pixels got wrong and wrong on 261 that pixels got right. After camera alignment, removing the one or two requested heads from the all-head calculation still gave 87.98% equal-variant credit. Comparing the aligned goal rise against these remaining heads yielded 163 wins versus 113 losses when the rankings disagreed. These counts weight pairs equally. The comparisons reuse episodes, and neither disagreement nor agreement tells us what information the judge actually used.

### Transfer to generated LIBERO videos

In the [public LIBERO subset](STRESS.md) the locked reader's final positive counts on the 41 reference demonstrations went from 1 to 10 after alignment. On the 383 generated videos they went from 3 to 5. No opening received a positive call from this reader. For the 211 high-versus-low instruction-alignment comparisons in 26 scenes, its aligned score gave 48.87% ordering credit at the opening and 69.09% at the end. The change was +20.22 points [9.91, 30.21] with equal scene weighting, resampling scenes within task. In the matched CPU calculation without alignment the corresponding values were 68.29% and 67.12%. The released ratings measure alignment. They provide no binary simulator truth about a generated ending.

## What if false alarms are especially costly?

After the WorldFailBench result we checked a stricter version of the four-command rise. This entire comparison on the external data is exploratory. Both rules were fixed before evaluating fresh physical starts. A positive requires exceeding the **largest** development timeout score, 1.213720. The binary version answers every question. The selective version answers no only below 0.579518, the 50th smallest of 506 development success scores. It leaves the middle and ties unresolved. The two tail ranks use 2% and 10% respectively after adding one to each class size. The two rules return identical positive calls.

This is a rank heuristic. Development inspection, shared starts, dependence among policies and external distribution changes prevent us from claiming a formal risk bound. The reported BA and false-positive rate (FPR) use only answered cases. “Skip +” and “Skip −” count unanswered positives and negatives. Lower BA gives no credit for any unanswered case. We retain the checks of 80% coverage per class, 85% BA, 2% maximum FPR and at least 50 answered negatives. These are pooled checks only.

| Test | Rule | TP | FP | Skip + | Skip − | BA | FPR | Lower BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development endings | All | 422 | 0 | 0 | 0 | 91.70% | 0.00% | 91.70% |
| Development endings | Abstain | 422 | 0 | 35 | 4 | 94.80% | 0.00% | 89.57% |
| Development adjacent | All | 422 | 304 | 0 | 0 | 61.66% | 60.08% | 61.66% |
| Development adjacent | Abstain | 422 | 304 | 35 | 51 | 61.39% | 66.81% | 56.62% |
| New endings | All | 148 | 0 | 0 | 0 | 94.05% | 0.00% | 94.05% |
| New endings | Abstain | 148 | 0 | 13 | 2 | 97.74% | 0.00% | 90.92% |
| New adjacent | All | 148 | 101 | 0 | 0 | 63.99% | 60.12% | 63.99% |
| New adjacent | Abstain | 148 | 101 | 13 | 16 | 64.52% | 66.45% | 59.23% |
| WorldFailBench | All | 12 | 3 | 0 | 0 | 50.67% | 0.54% | 50.67% |
| WorldFailBench | Abstain | 12 | 3 | 79 | 19 | 50.79% | 0.56% | 48.96% |
| WorldFailBench aligned | All | 487 | 11 | 0 | 0 | 86.94% | 1.97% | 86.94% |
| WorldFailBench aligned | Abstain | 487 | 11 | 52 | 28 | 90.23% | 2.08% | 84.43% |

On new endings the stricter all-answer rule found 148/168 successes and produced no positive calls on the 32 timeouts. The same rule falsely called 101/168 unfinished predecessors complete. Even the selective version had a **66.45%** false-positive rate among answered predecessor questions. Neither fresh ending comparison establishes the target error rate.

On aligned WorldFailBench the stricter rule detected 487/642 successes and made **11 false alarms out of 558 failures (1.97%)**. The selective version made the same 11 errors on 530 answered failures (2.08%). Removing 28 negatives pushed it over the limit. The binary rule thus met the pooled targets **retrospectively**. It took a correction informed by failure and a later decision rule. Treat neither as a new independent validation. A terminal answer on an execution still cannot establish whether a particular imagined future depicts realistic success.

## Does the stricter rule work at ordinary replans?

The stopping time makes a decisive difference. We left the high cutoff unchanged and applied it to **every complete +8 observation**, including the initial plan. Each score uses the task margin at +8 minus its value at +4. We ask whether *every* requirement holds at +8. We use no carry-forward and never insert a final picture to fill a short window.

Hits are detections among actual +8 successes. “Other yes” counts positives when the simulator did not report success at +8, divided by all such windows. Precision is the fraction of positive calls followed by success at that exact command. “Early” counts episodes with a positive call before actual completion, including episodes that timed out. In the final column only timeouts enter either count. The forecast row asks what the robot **executed**. It cannot tell us whether a generated scene was understood correctly.

On the 600 earlier executions, the strict reader fired 810 times on the real camera. It detected 35 of the 39 observed finishes. Yet 775 of its positive calls occurred at times when the task was incomplete. The same rule made no false alarms on the 94 individual timeout endings used to calibrate it. Applying it earlier in those same episodes produced at least one alarm in 50 of 94. This is why a test at the observed stop cannot validate a reader for routine use.

| Panel | View | Hits | Other yes | Precision | Early | Alert on timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier | Camera | 35/39 | 775/16393 | 4.32% | 416/600 | 50/94 |
| Earlier | Codec | 36/39 | 759/16393 | 4.53% | 419/600 | 53/94 |
| Earlier | Forecast | 28/39 | 1123/16393 | 2.43% | 446/600 | 66/94 |
| New | Camera | 12/13 | 241/5620 | 4.74% | 125/200 | 12/32 |
| New | Codec | 12/13 | 249/5620 | 4.60% | 127/200 | 12/32 |
| New | Forecast | 10/13 | 360/5620 | 2.70% | 145/200 | 21/32 |

On the fresh camera recordings we saw only **13** success instants on the regular grid of 5,633 windows. The rule detected 12 of them, together with **241 false alarms**, giving 4.74% precision. In 125/200 episodes it fired before completion. Consequently the 94.05% balanced accuracy at the two hundred selected endings does not justify using this signal as a command to stop.

The full-precision camera evidence came from the stored single-picture scores at the two scheduled times. For the 39 shared final instants, both pictures matched the separate CPU run byte for byte. The largest score difference was 0.0000079. No binary call changed. One development score fell 0.00000036 below the lower cutoff on the regular grid instead of tying it. This changed an abstention to a negative in the selective diagnostic. We kept the native scores in both analyses. [Counts, policy breakdowns and numerical checks](numbers/grid-endings.json)

On the 13 shared new instants, both pictures matched, the largest score difference was 0.00000477, and neither the binary nor selective decision changed.

## Replaying these checks

[Counts, calibration, grouping and intervals](numbers/stopping.json) include the development parameters, every cutoff, per-policy and per-appearance outcomes, answers on five clocks, anonymous groups, the orientation distances and each control. [Orientation code](orient_reader.py), [scoring and calibration](stop_reader.py), [decision rules](stop_rule.py) and [resampling](stop_stats.py) give the calculations. The fitted v23 weights and simulator recordings are private. The following commands verify the aggregate evidence, then optionally reproduce the pixel-only result from the [WorldFailBench archive](TRANSFER.md) using PyAV, Pillow and NumPy.

```bash
python -B verify_stopping.py
python -B stop_reader.py "$WORLD_ARCHIVE"
```

The aggregate check needs NumPy for paired intervals. It also runs without resampling as part of the standard library checks in `verify.py`. The public archive command checks both binary counts and within-variant ordering directly from the movies.
