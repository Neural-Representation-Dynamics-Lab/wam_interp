# Can a pretrained model recognize the change?

**No off-the-shelf question-answering model qualified for the intended use.** The development winner, Molmo3-8B, correctly judged both images on 8 of 100 spatial changes in executed camera views. The earlier simulator-trained vote got 75 of the same pairs right. Even the best three-frame result picked after looking at the table was 25/100. This is a test of short, small-camera clips with these questions. It does not rank the models on their own training objectives.

## A direct test with the answer known

We chose the first negative-to-positive transition between successive sampled endpoints in an earlier rollout. Each of five policies contributes two episodes per appearance per task. We asked a fresh question at each endpoint without showing the other endpoint. A correct pair requires two correct, definite answers. These endpoints can be many simulator commands apart. We evaluate the harder one-command comparison separately.

Development used different observations from demonstrations. The score was pairs correct on five spatial questions, 16 pairs each. The separate stove switch task did not influence the choice. We kept one wording per model and made a vote from the three best distinct models, Molmo3, RoboJudge and Flora. That vote got 31/80. The original, trained vote is a different system. The first table shows only the settings fixed on development and the two trained comparisons. [Protocol](METHODS.md) · [Prompts and versions](READERS.md) · [Every setting and uncertainty interval](numbers/screen.json)

| Method | Development /80 | Camera pairs /100 | False positives /100 | Misses /100 | Reconstructed pairs /100 | Switch pairs, camera /20 |
|---|---:|---:|---:|---:|---:|---:|
| Prior two-of-three | — | 75 | 4 | 23 | 76 | 19 |
| Prior committee | — | 67 | 2 | 31 | 65 | 19 |
| Molmo3, task | 36 | 8 | 72 | 43 | 7 | 19 |
| RoboJudge, strict | 28 | 8 | 48 | 70 | 7 | 18 |
| Flora NF4, brief | 27 | 7 | 30 | 75 | 8 | 14 |
| Qwen3-VL, strict | 26 | 3 | 33 | 82 | 2 | 0 |
| Pretrained vote | 31 | 9 | 44 | 71 | 8 | 18 |

False positives and misses count **camera** queries on opposite sides of a spatial change. An incorrect pair can have both errors. All listed readers answered those 200 spatial queries. The switch task measures a different visual cue with only three underlying starts. Its 19/20 for Molmo and 0/20 for Qwen illustrate how much results can depend on the question.

The operational rule required five more correct pairs than the stronger trained reference on each view, no extra false positives and at least 80 answered queries in each class. Molmo answered enough questions. The difference in correct pairs on camera was −67 percentage points, with three wins and 70 losses. For reconstructed images it was −69 points, four wins and 73 losses. The respective 95% intervals were [−73.83, −60.19] and [−77.23, −60.58], resampling the 15 spatial starts within their five tasks. Views and policies on a start remain together. The two views are repeated measurements of the same events.

As a diagnostic, Molmo's point-and-crop question with brief wording got 11/100 camera pairs, with 77 false positives. The best observed three-frame Flora result got 25/100, with 23 false positives and 56 misses. These settings did not replace the selected model.

## Reading a reward instead of asking yes or no

We also gave four checkpoints the three images for each endpoint and asked for a rating in the model's own format. Two histories from the same transition still went into **separate** calls. We compare the rating of the correctly completed requirement with the earlier negative. A higher rating is weaker evidence than correctly labeling each side without a comparison. The prompt adaptations and generation caps are described in [READERS.md](READERS.md).

| Reader | Higher on the positive | Tied | Higher on the negative | Reconstructed, higher / tied / lower |
|---|---:|---:|---:|---:|
| RoboFailAtlas, T | 63 | 2 | 35 | 64 / 2 / 34 |
| DenseReward | 48 | 18 | 34 | 50 / 20 / 30 |
| Flora NF4, rubric | 5 | 91 | 4 | 5 / 90 / 5 |
| RoboJudge, alignment | 5 | 63 | 32 | 6 / 59 / 35 |

Every row covers all 100 spatial pairs in both views. RoboFailAtlas ordered the most camera pairs correctly, but its average sigmoid scores were only 0.014 and 0.020. A default threshold of 0.5 is a separate question. RoboJudge's instruction rating often fell on these short clips. Its public task uses a full attempt. We test that use separately in [the video benchmarks](BENCHMARKS.md).

## One step before and at a change

This second comparison uses restored demonstrations, separate from the 120 rollout pairs. We took demonstrations 38–49 from each task and rendered each trajectory twice. There were 120 underlying demonstrations. Of 456 potential condition pairs, 26 lacked a first transition with enough history, leaving 430. We asked about the command just before the first transition and the command at the transition. The simulator provided both answers.

Two additional checks help interpret these numbers. Covering the central 48 × 48 pixels in each 128 × 128 view with gray can remove informative evidence or introduce artifacts. The second check changes the question while preserving the pixels. On the 406 images where the other requirement had the opposite truth, the correct action for a reader is to change its answer in the right direction.

| Reader | Both time points /430 | With center covered /430 | Answers changed by cover /860 | Flipped on new question /406 | Both questions right /406 | Food and basket subset /144 |
|---|---:|---:|---:|---:|---:|---:|
| Single-image v01 | 160 | 131 | 94 | 309 | 309 | 125 |
| Locked ensemble | 168 | 132 | 120 | 320 | 319 | 117 |
| Molmo3 | 42 | 39 | 145 | 253 | 100 | 35 |
| RoboJudge | 37 | 36 | 80 | 196 | 100 | 23 |
| Flora NF4 | 34 | 11 | 99 | 186 | 92 | 11 |
| Qwen3-VL | 15 | 16 | 81 | 188 | 70 | 24 |

All four adapted readers use one image at the wording selected on development. The trained ensemble gets its usual history. A flip requires two definite answers. Molmo gave two on 405 images and Qwen on 402. Each unresolved pair remains in the denominator. The basket subset uses tasks 0, 1 and 7, where several named foods share a destination. We changed the question only. These measurements test whether a reader distinguishes requirements. They say nothing directly about how the robot chooses its target.

| Native reward | Higher / tied / lower on the 430 changes | Both correct at 0.5 | At 0.8 | At 1.0 |
|---|---:|---:|---:|---:|
| RoboFailAtlas | 202 / 23 / 205 | 0 | 0 | 0 |
| DenseReward | 154 / 157 / 119 | 6 | 17 | 15 |
| Flora NF4 | 29 / 392 / 9 | 29 | 29 | 29 |
| RoboJudge | 56 / 326 / 48 | 33 | 7 | 7 |

For RoboJudge we map the integer to (rating − 1)/4. The other scales are model-specific. The threshold columns count strictly below before and at least the threshold after. A constant score fails every pair.

The [expected digit score](BENCHMARKS.md) improved correlation on whole public videos. It did worse on these short changes. With half credit for ties, RoboJudge's ordering score fell from 50.93% to 47.79%. Among the earlier 240 rollout pairs across both views including the switch, it fell from 42.08% to 33.13%. Resolving a tie can make an answer worse. The 430 cases repeat observations under two appearances, so they do not constitute 430 independent trajectories.

[Time and question changes](numbers/transitions.json) · [Simulator-trained comparisons](numbers/restored.json) · [Ordering and ties](numbers/diagnostic-order.json)

## Separate public test on generated videos

The 800 released RoboJudge-Bench videos include 267 failed, 337 partial and 196 full completions. For the three-image question, the left column counts exact agreement with that three-way label. The ranking column uses the conditional mean over the three definite letter choices with values 0, 0.5 and 1, even if the chosen answer is uncertain. Those ranks do not stand in for a definite answer. For a native reward the ranking is over the emitted reward itself. Higher area under the ROC curve (AUC) means a completed video tends to outrank an incomplete one. Constant scores receive half credit.

| Reader and interface | Correct three-way answers /800 | Scores for ranking | AUC for full completion |
|---|---:|---:|---:|
| Molmo3, three images | 387 | 800 | 0.7192 |
| RoboJudge, three images | 381 | 800 | 0.8091 |
| Flora NF4, three images | 405 | 800 | 0.7826 |
| Qwen3-VL, three images | 361 | 800 | 0.6852 |
| RoboFailAtlas, T head | — | 800 | 0.5988 |
| DenseReward | — | 800 | 0.5936 |
| Flora NF4, rubric | — | 792 | 0.7223 |
| RoboJudge, native alignment on video | — | 800 | 0.8299 |

Molmo selected the uncertainty option 13 times and RoboJudge once. These never earned exact credit. The eight missing rubric grades affect the Flora ranking. Native video inputs and three still images give different information. [All confusion matrices](numbers/public-readers.json) · [Longer video inputs and agreement filters](BENCHMARKS.md) · [Whole-video reward models](EPISODES.md)

## Repeating the questions on 600 complete episodes

The development comparison chose Molmo3 with the task prompt. We retained each frozen prompt and a two-vote agreement rule among Molmo3, RoboJudge and quantized Flora. If neither yes nor no gets two votes, the answer is unresolved. This extension measures performance on checkable images after the initial adoption test. Its results cannot overturn that test.

### Every scheduled check

Each view supplies the same 31,631 questions about 16,432 complete windows. We assessed visible requirements one at a time using the last image. The locked ensemble also receives history. Strict balanced accuracy (BA) averages the fraction of true conditions and the fraction of false conditions classified correctly. Unanswered questions earn no credit. FP counts positive answers to false conditions. Comparing every answer with the true opening bit gives a separate count of changes found and false changes. The true bit changed on 382 occasions. A false change can point in either direction.

| Reader | View | Correct | Unanswered | Strict BA | FP | Changes found | False changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v01 | Camera | 30159 | 0 | 94.55% | 846 | 272 | 1362 |
| v01 | Reconstruction | 30164 | 0 | 94.57% | 845 | 271 | 1356 |
| Locked | Camera | 30649 | 0 | 95.93% | 443 | 289 | 889 |
| Locked | Reconstruction | 30646 | 0 | 95.89% | 438 | 289 | 892 |
| Locked, abstaining | Camera | 29355 | 1952 | 91.51% | 117 | 213 | 277 |
| Locked, abstaining | Reconstruction | 29372 | 1919 | 91.58% | 133 | 214 | 295 |
| Molmo3 | Camera | 23071 | 7 | 68.33% | 4926 | 195 | 8366 |
| Molmo3 | Reconstruction | 22958 | 12 | 67.38% | 4840 | 193 | 8472 |
| RoboJudge | Camera | 25147 | 0 | 68.79% | 1719 | 117 | 6219 |
| RoboJudge | Reconstruction | 24986 | 0 | 67.73% | 1682 | 116 | 6379 |
| Qwen3-VL | Camera | 21314 | 32 | 52.35% | 3296 | 63 | 9966 |
| Qwen3-VL | Reconstruction | 21375 | 46 | 52.63% | 3274 | 69 | 9897 |
| Flora NF4 | Camera | 24442 | 1 | 65.82% | 2022 | 84 | 6890 |
| Flora NF4 | Reconstruction | 24310 | 2 | 65.19% | 2058 | 91 | 7028 |
| Vote among pretrained readers | Camera | 24932 | 1 | 69.50% | 2261 | 118 | 6434 |
| Vote among pretrained readers | Reconstruction | 24731 | 2 | 68.43% | 2284 | 116 | 6632 |

The single-picture v01 reader beat the selected Molmo3 setting by 22.41 percentage points [19.46, 25.41] in raw fraction correct on the camera and 22.78 [19.89, 25.78] in reconstruction. Restricting the comparison to answered questions gave 22.39 and 22.75 points. Even giving Molmo3 credit for every skipped answer gave 22.39 and 22.74 points. On the camera, v01 fixed 7,913 mistakes or missing answers and lost 825 correct answers in the comparison counting all questions. These are matched inputs but different training histories. The specialized reader was trained on this task family using simulator labels.

We timed 96 questions before the full run for Molmo3 and RoboJudge, without consulting correct answers. We tried three batch sizes twice each, in forward and reverse order with a warmup before the first timing at each size. We kept the original size unless another fit within 31 GiB and saved at least 10% of the total timed seconds. Molmo3 kept 12 and RoboJudge kept 16. All repeated and alternate batches gave the same first answers on that sample. This is a check on input batching, separate from the [throughput study](SPEED.md). [Batch records](numbers/batch-shapes.json)

### The exact command at which the task finishes

The single-picture systems each received 2,280 requirement questions about the two actual camera observations at T−1 and T, in separate contexts. The two other rows for the locked reader use their original rolling contexts. A task is successful only when all requirements are true. A single negative is a task negative. Otherwise an unanswered requirement leaves completion unknown. The first five columns partition the 506 successful attempts. The last column counts two definite negative answers among the 94 timeouts.

| Reader | Exact | Both no | Both yes | Reversed | Unanswered | Both no on timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v01 | 193 | 286 | 24 | 3 | 0 | 91 |
| Locked | 217 | 245 | 42 | 2 | 0 | 92 |
| Locked, abstaining | 123 | 86 | 1 | 0 | 296 | 82 |
| Molmo3 | 8 | 285 | 176 | 35 | 2 | 77 |
| RoboJudge | 9 | 398 | 82 | 17 | 0 | 90 |
| Qwen3-VL | 13 | 398 | 82 | 13 | 0 | 92 |
| Flora NF4 | 7 | 441 | 53 | 5 | 0 | 90 |
| Vote among pretrained readers | 7 | 404 | 82 | 13 | 0 | 89 |

On successful pairs v01 got 188 right that Molmo3 missed, and lost three. Its advantage was **36.56 percentage points [32.63, 40.64]**. Even giving Molmo3 credit for both unresolved pairs left 36.17 points. The strongest exact count among the four pretrained readers was 13/506. That figure is descriptive. We did not replace the preselected reader. Intervals use paired draws of starts within task. [All results, paired counts and alternative denominators](numbers/off-the-shelf.json)

### Can the score detect a change even when the word is wrong?

In a separate diagnostic we kept the score for Yes minus the score for No before the final word decision. A task score takes the smaller of the required margins. An additional comparison averages the four readers’ margins for each requirement before taking that minimum. It does not calibrate them to a common scale. On a success the last picture should score higher than the preceding one. Count a tie as half.

On the 506 adjacent pairs, ordering credit was 44.37% for Molmo3, 47.73% for RoboJudge, 51.09% for Qwen3-VL, 49.11% for Flora and 52.17% [48.27, 56.15] for the average. The single-picture v01 was at 92.79%, and the locked ensemble at 96.25%.

The task looks easier when comparing **observations from different windows**. Consider each policy, suite, task and requirement separately. Start with a false requirement and compare its actual camera score after a gain with its score after staying false. Molmo3 reached 79.99% credit with equal weight on the 118 supported cells out of 190 (34,538 comparisons). Yet when ranking all 31,631 questions by change evidence, its average precision was 0.0203. We reverse the score when the opening condition is true. The corresponding values were 0.2366 for v01 and 0.5134 for the locked ensemble. Performance on a balanced comparison need not yield a reliable alarm when changes are rare. [Margin tests, cell support and per-policy counts](numbers/question-order.json)

## Does the alignment rubric locate the step of success?

RoboJudge never gave a score of 5 when it saw **only the last few commands** of our long tasks. We used the native instruction-alignment prompt with the canonical full instruction and three real camera pictures taken seven, four and zero commands before the query. The video processor repeated the last image to pad each request to four images. Every one of 1,200 calls retained that image. The two queries in an episode end at T−1 and T respectively. As the query advances, all three sampling times move. This differs from the [fixed-history check](HELD.md).

All 600 episodes produced two valid grades. Across the 1,200 requests the counts at grades 1 through 5 were 706, 465, 24, 5 and 0. On the **506 successful executions**, the emitted grade rose 50 times, stayed unchanged 416 times and fell 40 times. The expected grade rose 253 times, stayed unchanged five times and fell 248 times. With ties worth half, the ordering credit moved from 50.99% to 50.49%. The paired difference was −0.49 percentage points [−4.37, 3.44] over starts within task and [−5.15, 3.82] over whole tasks.

At the fixed cutoff of 4.5, both readings rejected all 94 timeouts on both calls, but neither identified a single successful transition. The final-picture AUC comparing successes with timeouts was 0.606 with the integer and 0.617 with the expected grade. A short glimpse that omits earlier parts of a multistep instruction may provide little evidence that the entire instruction was followed. This result concerns this exact input and rubric. It does not establish how the judge would assess the full history. The [33-image test](EPISODES.md) uses two other checkpoints.

[Paired grades, rows before and columns at the end](numbers/alignment-grades.json) · [Ordering and timing results](numbers/native-transfer.json)

## Can a longer video recover the missing information?

The three-image result motivated a further check. We wrote down the additional comparisons before collecting the new outputs. They use the **same 600 episodes** and cannot count as an independent replication. We added five conditions to the original one. In every condition, we show each endpoint separately. The model receives no simulator bit, time index, action, other attempt, or previous answer.

* **3 images** uses the rolling camera history above.
* **33 full** uses the same 32 recorded times across the attempt through T−2 as [the progress models](EPISODES.md). The final picture is T−1 in one call and T in the other.
* **33 late** uses the same number of input slots. The first 32 take the nearest recorded image on an equally spaced grid covering T−8 through T−2 inclusive. This reuses seven distinct instants. The two calls differ only at the last image, just as in the full history.

We verified all 3,600 original image positions against the new inputs and matched all 1,200 instructions. Every picture was resized to 128 × 128 as in the short test. The 8B models used higher resolution. All three histories here used the same four-frame-per-second metadata, even though the chosen simulator times need not be equally spaced. The processor padded the 33-image lists to 34 images by repeating the last one. The broad and late lists match in sequence length and resolution. They differ in repetition, implied speed, the initial scene shown and evidence about earlier subgoals.

We used the same RoboJudge-9B checkpoint, image processor, query order and greedy decoding throughout. We compared its native alignment prompt with the [short video question used on the public benchmark](replay_completion.py). The latter asks about a generated video, even though these clips are actually simulator executions. Only C means fully complete. A and B mean incomplete. D and other answers are unresolved. We keep the original prompts intact to test transfer. For the native prompt we report both the emitted grade and its conditional expectation.

There were no unresolved calls across the six conditions. For 506 successes, an exact pair means no at T−1 and yes at T. TP counts yes at T, and early yes counts yes at T−1. For the 94 timeouts, TN counts no at T. A timeout alarm is either call positive. A quiet timeout has two negatives. Final balanced accuracy (BA) averages TP/506 and TN/94. The exact test counts both decisions, so it has a different denominator and a different meaning.

| Rule | History | Exact | TP | TN | Early yes | Timeout alarm | Quiet timeout | Final BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Grade 5 | 3 images | 0 | 0 | 94 | 0 | 0 | 94 | 50.00% |
| Grade 5 | 33 late | 0 | 0 | 94 | 0 | 0 | 94 | 50.00% |
| Grade 5 | 33 full | 15 | 113 | 93 | 110 | 1 | 93 | 60.63% |
| Mean ≥4.5 | 3 images | 0 | 0 | 94 | 0 | 0 | 94 | 50.00% |
| Mean ≥4.5 | 33 late | 0 | 0 | 94 | 0 | 0 | 94 | 50.00% |
| Mean ≥4.5 | 33 full | 15 | 113 | 93 | 110 | 1 | 93 | 60.63% |
| Question | 3 images | 24 | 101 | 83 | 86 | 11 | 83 | 54.13% |
| Question | 33 late | 7 | 38 | 90 | 32 | 4 | 90 | 51.63% |
| Question | 33 full | 8 | 385 | 79 | 382 | 16 | 78 | 80.06% |

![Of 385 successes called correctly at the end by the direct question with a full history, 377 were already positive one command before completion.](figures/history-length.png)

**More history helped recognize an ending. It rarely located the transition.** With the full history, the direct question correctly called 385 of 506 final successes. In 377 of those 385 cases it had already said yes one command too soon. In five other successes it changed from yes to no. For the grade threshold, 98 of 113 final hits were already positive. The direct question added 272 final hits relative to the grade threshold but also 272 early positives. No success was timed exactly by both rules.

| Paired change in points | Exact pair [95%] | Final BA [95%] |
| --- | ---: | ---: |
| Full − late, grade 5 | +2.96 [1.79, 4.21] | +10.63 [8.31, 12.89] |
| Full − late, question | +0.20 [-1.19, 1.44] | +28.44 [25.02, 31.82] |
| Question − grade 5, full | -1.38 [-2.92, 0.19] | +19.43 [15.50, 23.29] |
| Interaction | -2.77 [-4.74, -0.82] | +17.80 [13.11, 22.29] |
| Full − late, mean | +2.96 [1.79, 4.21] | +10.63 [8.31, 12.89] |

The interaction subtracts the grade effect of full versus late from the question effect. Intervals resample six starts within each task, retaining all policies, views and clocks, 10,000 draws with seed 19122026. For the two primary grade contrasts the wider 97.5% intervals were **[1.62, 4.43]** points for exact timing and **[8.01, 13.17]** for final BA. Sampling the ten tasks instead gave [1.18, 4.91] and [3.86, 17.82] respectively. Even the full history left 491 successful pairs mistimed under the grade rule.

The native grade from the full history rose on 29 successful pairs, fell on 25 and tied on 452. Its ordering credit was 50.40%. The expected grade rose on 240, fell on 253 and tied on 13, yielding 48.72%. This test answers why a short clip may give very few positive grades without assuming that a high score at the end implies a precise answer about the immediately preceding moment.

[Grades, joint decisions, task and policy results](numbers/history.json) · [Paired calculations](history_stats.py) · [Replay of the counts and intervals](verify_history.py)
