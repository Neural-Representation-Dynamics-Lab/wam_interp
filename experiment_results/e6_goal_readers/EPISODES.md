# Rating a whole attempt with two released 8B models

A short history can miss the beginning of an action. We therefore compared [RoboReward-8B](https://huggingface.co/teetone/RoboReward-8B/tree/3a185b4fce2b1253643105be1f234ae618b9732f) with [Robotic Reward-R1](https://huggingface.co/pkulium/RoboReward-R1/tree/f6183d3fb865899539bc6454846c77bdc1eb17b4) on the same 33-frame inputs. Both produce grades from 1 to 5. The former received supervised training. The latter also uses reinforcement learning and produces an explanation before the grade.

## What counts as a correct answer?

The [Reward-R1 paper, Table 1](https://arxiv.org/html/2612.19314v1#S4.T1) reports a reduction in **mean absolute grade error** from 0.597 to 0.499 on RoboRewardBench. This is an episode-weighted number. It is different from an equal average across data sources. For the three binary tests below, only grade 5 counts as complete. We show the consequences of accepting grade 4 too without using that result to select a rule.

| Question | Inputs | Reference |
|---|---|---|
| Does the rating agree with the released grade? | All 2,831 RoboRewardBench test rows | An ordinal progress rating on the scale 1–5 |
| Does the ending meet the instruction? | 800 generated RoboJudge-Bench videos | Only the full completion category is positive |
| Did a physical attempt meet the task requirement? | 1,200 LIBERO records from WorldFailBench | Recorded binary outcome, including rows sharing a video |
| Can the reader identify the instant of completion? | Two calls per episode on our 600 executions | All required simulator predicates, exactly at T−1 and T |

Only the first comparison measures error on the published RoboRewardBench task. The other three test transfer to different endpoints. We never use the later execution to label the content of an imagined movie. [Threshold feasibility](CUTOFFS.md) is a separate follow-up.

## What reached the model?

For public videos we decoded the entire file and took 33 equally spaced frame indices from first through last, rounding to the nearest integer and to even at an exact tie. A short video may repeat a frame. We resized each RGB image with bicubic interpolation, preserving aspect ratio and padding equally with neutral gray to a 512 square. Both models saw the same decoded frames and instruction. We set timing metadata to 2 fps, repeated the last frame to complete a two-frame patch and disabled extra sampling and resizing. A short recording can supply the same instant more than once. The [paper's clip protocol](https://arxiv.org/html/2612.19314v1#S3) describes policy rollouts. We do not assume that its benchmark preprocessing matched our own.

For the simulator test both calls have **exactly the same first 32 images**. We chose the nearest stored observation to each of 32 equally spaced commands from 0 through T−2, breaking ties toward the earlier time. We used executed camera pictures from recorded plan windows and intervening observations, preferring the latter where both were available. The final picture was either T−1 or T, independently verified against the primary controls. Each call was issued separately in shuffled order. We used the original camera resolution before resizing, without passing the time, action sequence, success, policy, simulator state or other query. A secondary test changes both resolution and frame count to eight 256-square images spanning the same clip. It cannot isolate which factor matters.

We used each checkpoint's model-card prompt with its original text and task insertion, greedy generation and bfloat16 inference. Each full run uses batches of ten, with a final partial batch where needed. Both low-resolution runs use batches of 16. The supervised model gets 64 new tokens. We take the first grade in its ANSWER field and allow an isolated digit as a fallback. R1 gets 2,048 new tokens. We take the first digit from 1 through 5 in its first answer field. We report stricter parse counts separately. We kept numerical results, without publishing generated explanations. [Input, decoding and score code](r1_video.py)

The whole-task analyses were fixed locally after the earlier image-reader and RoboJudge evidence. They are exploratory. They use the same episodes and public videos as earlier tables and cannot be counted as new independent replications.

## Grade benchmark and dependence

We checked [the fixed test release](https://huggingface.co/datasets/teetone/RoboReward/tree/469b9af76e8539e8d2ac553b081307738fd92ca5) against its metadata and video hashes. The 2,831 grades comprise 1,000 RoboArena rows and 1,831 from 22 Open X-Embodiment sources. The 2,551 distinct video files produced 2,830 unique combinations of video bytes and task. We queried each combination once and restored every row for reporting. The [split check](numbers/reward-overlap.json) found no identical test videos among the training files and one in validation. This cannot rule out near duplicates, overlapping underlying trials or other prior exposure.

We fixed one combination before measuring either checkpoint. Give each model equal weight, average its conditional five-digit probabilities with the other model's and return the smallest grade whose cumulative probability reaches one half. The median minimizes absolute error under the proposed distribution. It need not minimize error under the actual ratings. The logits are conditional on the generated text up to the answer. We use a point mass at the emitted integer if its logits cannot be aligned. An unparsed benchmark call contributes a point mass at 3 to the mixture and a prediction of 3 to individual grade error, with best and worst error bounds. It earns no exact or within-one credit individually. The mixture has a defined output even in this case. On binary tests a missing answer never counts as a correct decision.

We report the R1 minus supervised difference and the mixture minus R1 difference, retaining their sign so negative is better for grade error. We use 10,000 paired resamples over rows and another 10,000 over related attempts within source. The latter links exact video copies, attempts sharing an original example and views with the same RoboArena prefix. There are 1,172 such families, including 158 for RoboArena. We show 95% intervals and wider 97.5% intervals on both primary family comparisons. These intervals quantify sampling variation conditional on the fitted models, source roster and released grades. [Indexing code](rewardbench.py) · [Grade metrics](reward_metrics.py)

### What happened with the same video inputs?

The two systems returned a valid integer in the requested format with aligned digit logits on every question. This is 2,830 distinct inputs and 2,831 ratings per system. The grade error is the mean absolute distance to the released integer. Lower is better. The first four numerical columns are errors. The next two are counts out of 2,831. The last column reduces both grades to a binary decision about full completion.

| Method | Per rating | Per source | RoboArena | OXE | Exact | Within one | Grade 5 balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboReward | 0.4437 | 0.3558 | 0.6290 | 0.3424 | 1,833 | 2,632 | 81.86% |
| Reward-R1 | 0.5334 | 0.4409 | 0.7130 | 0.4353 | 1,756 | 2,522 | 84.05% |
| Equal mixture | 0.5129 | 0.4192 | 0.6970 | 0.4123 | 1,774 | 2,544 | 84.57% |

| Grade error difference | Estimate | Rows, 95% | Families, 95% | Families, 97.5% |
| --- | ---: | ---: | ---: | ---: |
| R1 − supervised | +0.0897 | [0.0629, 0.1166] | [0.0607, 0.1186] | [0.0569, 0.1228] |
| Mixture − R1 | -0.0205 | [-0.0265, -0.0148] | [-0.0269, -0.0147] | [-0.0278, -0.0138] |

**On this matched input protocol the supervised checkpoint had lower grade error.** Reward-R1 improved on 349 rows, tied on 1,969 and did worse on 513. Its mean absolute error was higher on 16 of 23 sources. The mixture improved on Reward-R1 but did not recover the supervised result. Meanwhile the binary balanced accuracy was higher for Reward-R1 than for the supervised checkpoint. A correct decision that a trial was incomplete can still miss the amount of progress by several grades.

The direction of the grade comparison differs from the published Reward-R1 result. We compared the two specified systems on the same 33 images using the rubrics and decoding rules above. We cannot attribute the discrepancy to any one preprocessing, training or inference choice. The intervals quantify the difference within this protocol. They are not confidence intervals against an external paper.

[All 23 sources, grade tables, dependence groups and paired errors](numbers/reward-benchmark.json)

## Why the published averages differ

We report both ways to aggregate error. With one vote per test row, the 1,000 RoboArena ratings carry 35.3% of the weight. With one vote per source, RoboArena carries 1/23 or 4.35%. A gain concentrated in real robot attempts can therefore look much smaller in the second calculation.

The [original RoboReward paper, Table 1](https://arxiv.org/html/2601.00675v1) reported overall source-averaged error 0.665 for the supervised 8B model. Using the same nominal checkpoint, [Robotic Reward-R1, Tables 1 and 2](https://arxiv.org/html/2612.19314v1#S4.T1) reported 0.597 versus 0.499 by row and 0.410 versus 0.402 by source for supervised versus reasoning. The difference between 0.665 and 0.410 is **not** a weighting change. The two teams also evaluated the model differently. We compare paired predictions in our own run.

Other released reports include the [JevAny-Robotics-4B results](https://huggingface.co/SimpleJev/JevAny-Robotics-4B-LoRA/blob/7d02d8f62be529779be0f2f1bb348a2a36636a87/eval/roboreward.md), with 0.373 per rating and 0.309 per source using the most probable answer. That evaluation used native media and a different score interface. We have no paired confidence interval against their published number. We do not infer a leaderboard position from those comparisons.

The [27B JevAny report](https://huggingface.co/SimpleJev/JevAny-Robotics-27B-LoRA/blob/ca6722490276b5d37dbf8bf23ddffdafe581ce71/README.md) illustrates why a ranking needs an explicit unit. It reports 0.282 for JevAny and 0.225 for Flora when equally weighting sources. The corresponding per-video figures are 0.347 and 0.377, a reversal with a paired difference interval spanning zero. We did not run the 27B JevAny model. A single 40 GB card cannot hold its full BF16 weights. The separate [quantized Flora checks](READERS.md) use another task and cannot verify that comparison.

## Transfer to simulator timing

In [Table 3 of the Reward-R1 paper](https://arxiv.org/html/2612.19314v1#S4.T3), the model correctly rated the final outcome on 87.5% of LIBERO-Spatial, 93.8% of LIBERO-Object and 71.9% of LIBERO-Goal rollouts. Those tests used whole episodes of one base policy and scored grade 5 as success. We kept that decision rule. Our five policies ran on LIBERO-10 and appearance variants. We ask a harder timing question on the successes, and compare endings separately on the full set.

The pooled task success rate here was 506/600, or 84.33%. An always-positive rule therefore has high raw accuracy on the endings but only 50% balanced accuracy and **zero** correct transitions. On that panel Reward-R1 reached 313/600 raw accuracy, detecting 227/506 successes and rejecting 86/94 timeouts. Comparing that raw number with the paper's three percentages would confound task, camera, policy, sampling and class balance.

### Sensitivity to the size and length of the clip

The [crossed comparison](FORMATS.md) separates changes in frame count and image size. We kept both original sets of answers for that analysis.

“Both right” counts a negative at T−1 followed by a positive at T on successful attempts. “Early alarms” includes every positive at T−1 across all 600 attempts. Order credit uses the emitted grade on the 506 successful pairs, with half for ties.

| Reader and clip | Both right /506 | Early alarms /600 | Hits at T /506 | Correct timeout ends /94 | Both negative /94 | Order credit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboReward, 33 frames | 6 | 11 | 14 | 92 | 92 | 51.48% |
| RoboReward, 8 frames | 0 | 0 | 0 | 94 | 94 | 50.59% |
| Reward-R1, 33 frames | 27 | 230 | 227 | 86 | 85 | 50.30% |
| Reward-R1, 8 frames | 1 | 4 | 2 | 94 | 94 | 50.10% |

Using the 33-frame input instead of the smaller clip improved exact timing by 5.14 points [2.87, 7.60] for Reward-R1 and 1.19 [0.60, 1.76] for RoboReward. In the smaller setting RoboReward never called a single endpoint complete. Reward-R1 gave two negatives on 501 of 506 successes. Low timeout alarm rates can therefore reflect a blanket negative answer. [Reward-R1 checks](numbers/episodic.json) · [RoboReward checks](numbers/episodic-sft.json)

### Did the last frame survive preprocessing?

We checked this after seeing the Reward-R1 timing result. We ran the same processor on the paired camera clips and compared the unpadded token IDs and the bfloat16 representations of the pixel patches **before** the vision encoder. This checks for a dropped or repeated last frame, without claiming that the model extracted the right visual feature.

| Inputs to Reward-R1 | Same text IDs and preceding patch groups | Different final patch on successes | Different final patch on timeouts |
|---|---:|---:|---:|
| 33 images, 512 square, 17 temporal groups | 600/600 | 506/506 | 93/94 |
| 8 images, 256 square, 4 temporal groups | 600/600 | 506/506 | 93/94 |

The default limits in the two processor files differ, eight frames for RoboReward and 768 for Reward-R1. We explicitly turned off processor resampling and resizing for both. An offline replay from the source images checked **every pixel patch tensor** after each model’s own preprocessing, including dtype and patch grid. They matched exactly between checkpoints on all 1,200 long and all 1,200 short simulator inputs. This checks visual inputs only. The task prompts and models differ. [Processor cross-check](numbers/same-patches.json)

The one identical ending was already identical in the source photos and occurred on a timeout. Each long prefix had 32 slots, with 32 distinct images in 590 cases and 31 in ten. The 433 tied grades on successes therefore cannot be explained by an unchanged last input. The changed pixels could still be irrelevant to the task or insufficient to reveal contact. [Input audit and processing digests](numbers/terminal-frames.json)

### When the last picture carries the answer

On the 506 successes, Reward-R1 gave the same integer grade to both clips **433 times**. It raised the grade 38 times and lowered it 35 times. The expected digit broke almost all ties, but gave the later clip a higher score on only 253 pairs, with 250 reversals and three ties. Ordering credit stayed at 50.30% either way.

We required a grade below five before success and five on success. Reward-R1 answered both calls correctly on **27/506**. It declared both complete on 200, neither complete on 258 and reversed the correct order on 21. It gave two negative answers on 85 of the 94 timeouts. Lowering the completion threshold to four gave 26 correct transitions. Every one of the 1,200 long calls produced a parsable grade in the requested format.

The trained ensemble answered 217/506 pairs correctly with its usual rolling history. The paired difference for Reward-R1 was −37.55 percentage points [−41.97, −33.27] using 10,000 resamples of starts within task. The two readers have different training, image histories, resolutions and outputs. A large gap here cannot be attributed to model size or reasoning alone. With the final frame considered alone, Reward-R1 got 227 successes and 86 timeouts right, for 68.18% balanced accuracy. A reader can recognize a plausible ending without identifying exactly when it first became true.

| Policy | RoboReward exact pairs | Reward-R1 exact pairs | Trained reader exact pairs |
|---|---:|---:|---:|
| FastWAM IDM | 1/102 | 2/102 | 48/102 |
| OpenWAM | 4/109 | 8/109 | 52/109 |
| LingBot-VA | 0/98 | 4/98 | 36/98 |
| Faster-WAM | 1/93 | 9/93 | 44/93 |
| Long-WAM IDM | 0/104 | 4/104 | 37/104 |

RoboReward identified 5/296 transitions on the ordinary scene and 1/210 on appearance variants. The corresponding Reward-R1 counts were 20/296 and 7/210. Both models identified one transition correctly and both missed 474. Reward-R1 alone got 26 right, RoboReward alone got five. The paired advantage of Reward-R1 was **4.15 percentage points** [1.78, 6.67] resampling starts within task and [0.61, 7.46] resampling whole tasks.

RoboReward rarely emitted 5, with only 27 such answers across both calls in all 600 episodes. It rejected both observations on 92/94 timeouts but recognized only 14/506 successful endings. Its emitted grade ranked the terminal image higher in 24 cases and tied in 473. Its expected grade improved that ordering credit from 51.48% to 62.75%. A reader can detect a subtle change in score and still fail to place the decision boundary correctly.

## Did the generated videos meet their instructions?

On RoboJudge-Bench, Reward-R1 gave grade 5 to 286 of 800 videos. Only **133 of those 286** were full completions in the released labels, giving 46.50% precision. Among the 153 false alarms, 111 were in the intermediate category and 42 had the lowest completion grade. The model missed 63 of 196 full completions.

Balanced accuracy for this rule was 71.26%. The original RoboJudge instruction-alignment score at 5 gave 76.95%, a paired difference of −5.69 points for Reward-R1 [−10.21, −1.15]. Asking RoboJudge directly for the completion category gave 81.06%, a difference of −9.80 points [−13.76, −5.90]. These intervals resample source–task groups within source. We include every abstention in the denominator. [Direct question, uncertainty and labeling conventions](BENCHMARKS.md)

Reward-R1’s ranking credit over all complete–incomplete pairs on these clips rose from 75.40% to 79.59% using the expected grade. Ranking is easier than issuing individual labels at a low false-alarm rate. These clips have external reference labels. Our own generated LIBERO futures do not.

For both tests below numbers before and after the slash give correct answers and class size. The primary rule uses the top grade. The 4+ rule also accepts near-completion.

| Reader and test | Complete at | Hits | Correct negatives | Missing | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| RoboReward · WorldFailBench | 5 | 50/642 | 552/558 | 0 | 53.36% |
| RoboReward · WorldFailBench | 4+ | 629/642 | 380/558 | 0 | 83.04% |
| RoboReward · Generated | 5 | 68/196 | 559/604 | 0 | 63.62% |
| RoboReward · Generated | 4+ | 112/196 | 487/604 | 0 | 68.89% |
| Reward-R1 · WorldFailBench | 5 | 323/642 | 475/558 | 0 | 67.72% |
| Reward-R1 · WorldFailBench | 4+ | 578/642 | 325/558 | 0 | 74.14% |
| Reward-R1 · Generated | 5 | 133/196 | 451/604 | 0 | 71.26% |
| Reward-R1 · Generated | 4+ | 165/196 | 380/604 | 0 | 73.55% |

### Did the grade parser lose any decisions?

Each long and short timing test has two calls per execution. Each byte-identical family of WorldFailBench movies receives one model call. We separately counted parsed grades, strict compliance with the expected response format, and the ability to locate the rating at the correct generated token.

| Reader and input | Calls | Grades | Strict format | Aligned logits |
| --- | ---: | ---: | ---: | ---: |
| RoboReward · 33 frames | 1200 | 1200 | 1200 | 1200 |
| RoboReward · 8 frames | 1200 | 1200 | 1200 | 1200 |
| RoboReward · WorldFailBench | 1103 | 1103 | 1103 | 1103 |
| RoboReward · Generated | 800 | 800 | 800 | 800 |
| Reward-R1 · 33 frames | 1200 | 1200 | 1200 | 1200 |
| Reward-R1 · 8 frames | 1200 | 1200 | 1200 | 1200 |
| Reward-R1 · WorldFailBench | 1103 | 1103 | 1103 | 1103 |
| Reward-R1 · Generated | 800 | 800 | 800 | 800 |

### Balanced accuracy and raw accuracy point in different directions

With the same grade-5 rule, RoboReward found only 68 of 196 completions but made 45 false alarms. Reward-R1 found **65 additional completions at the cost of 108 additional false alarms** in aggregate. Because incomplete clips outnumber complete ones, Reward-R1 got fewer individual answers right (584 versus 627 out of 800), even as its balanced accuracy rose by 7.64 percentage points [3.91, 11.53]. Balanced accuracy gives the two classes equal weight.

On [WorldFailBench](TRANSFER.md), Reward-R1 improved balanced accuracy by 14.36 points [10.07, 18.58] using the same strict decision. Here 642 of 1,200 labels are positive. With the alternative grade-4-or-higher rule, RoboReward reached 83.04% versus 74.14% for Reward-R1. The relative order depends on the cutoff. At that relaxed decision RoboReward still called 178 of 558 failures complete. These paired intervals use the 558 source–task groups and the 60 setting pairs, respectively. The [dependence check](TRANSFER.md) also accounts for videos reused across settings. [Paired counts and intervals](numbers/rating-comparison.json)

## What changes when the negative is just one command away?

We designed this analysis after observing the tied Reward-R1 grades. Each comparison uses the same successful attempt twice. **A** is the first successful observation. **B** is the observation one command earlier in that same episode. **C** is the last observation of another attempt that timed out. The simulator says only A meets the full instruction. Each model retains its own input history. The 8B readers see identical prefixes for A and B.

- **Same start and appearance.** Match all successful and timed-out policies under the same setting. A setting with three successes and two timeouts contributes six triples. There were 172 triples from 101 successful episodes and 74 timeouts, spanning 32 physical starts and nine tasks.
- **Same start and policy.** Compare appearances instead. There were 86 triples from 35 physical starts and nine tasks. The ordinary appearance supplied every successful attempt in this subset. This comparison is sensitive to appearance and difficulty.

For each triple compare A against C, B against C and A against B using the same weight. Higher scores receive one point, lower scores zero, ties or missing scores half. The second comparison has **no correct ordering** because B and C are both incomplete. It tests for a large score difference even before success. We use the expected progress grade, falling back to the emitted grade if the token scores are unavailable. The trained camera readers use the smallest score margin among the required conditions. Intervals resample physical starts, with every triple preserved within a start. The supplemental results include whole-task resampling, equal weight per start and the discrete decisions.

The table uses matched triples with the same physical start and appearance. A is the first success, B is the preceding image from the same successful episode, C is the final observation of a timeout. Each method's score is computed without seeing the other candidates.

| Reader | A over C | B over C | A over B | A over C minus B over C, points [95%] |
| --- | ---: | ---: | ---: | ---: |
| Reward-R1 | 86.63% | 88.37% | 46.22% | -1.74 [-4.44, 1.06] |
| RoboReward | 87.21% | 87.21% | 63.08% | +0.00 [-1.53, 1.43] |
| RoboJudge | 71.51% | 71.51% | 50.87% | +0.00 [-5.13, 5.06] |
| Single image | 93.02% | 71.51% | 81.40% | +21.51 [12.77, 30.88] |
| Locked reader | 93.02% | 80.81% | 82.56% | +12.21 [6.10, 19.07] |

![Comparing task scores across attempts and across adjacent instants](figures/comparison-order.png)

Reward-R1 gave **86.63%** ordering credit to success over timeout in the first comparison. Credit was **88.37%** using the picture just before success instead, when the task was still incomplete. Comparing the success with that preceding observation directly gave **46.22%**. On all 506 successes, without selecting a matched timeout, adjacent ordering credit was 50.30% [46.74, 53.90]. The last interval includes 50% and does not establish equivalence.

This is an example of how a progress grade can separate attempts while providing little evidence about the exact instant of success. A high score at B could be appropriate for assessing progress. We cannot identify the cue from this comparison. Rollout length, camera history, policy, appearance and the stage of the task can all matter. [Matched counts and paired intervals](numbers/comparison-order.json) · [Comparison code](comparison_order.py)

## Can a small forced-choice judge abstain usefully?

As an additional noncommercial research check, we used [JevAny-Robotics-4B-LoRA v0.4](https://huggingface.co/SimpleJev/JevAny-Robotics-4B-LoRA/tree/7d02d8f62be529779be0f2f1bb348a2a36636a87) on [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) with [this JevAny revision](https://github.com/BruceSheng1202/JevAny/tree/c99c5bd88c471c0c1aa5adebba6646731f0d0b46). We obtained the public adapter under its [noncommercial terms](https://huggingface.co/SimpleJev/JevAny-Robotics-4B-LoRA/blob/7d02d8f62be529779be0f2f1bb348a2a36636a87/LICENSE). No model weights, training data or upstream package are included here.

We supplied the same task text and 33 sampled images as for the larger readers, using our own [five answer options](choice_reader.py) at the end of the video. The model returned logits over the options directly. We retained the modal answer. For comparison we also used its median and the median of an equal mixture with R1. All methods use grade 5 for complete. No thresholds were selected on any evaluation panel.

For the interval diagnostic we kept the uncalibrated probabilities and took the 5th and 95th percentiles of the grade distribution, following the [checkpoint card](https://huggingface.co/SimpleJev/JevAny-Robotics-4B-LoRA/blob/7d02d8f62be529779be0f2f1bb348a2a36636a87/README.md). Only a one-grade interval gives an exact ordinal label. For the binary test we can give a negative when the upper grade is below 5 and a positive when the lower grade equals 5. All other cases are unanswered. An exact transition requires two correct answers. This transfer uses different media and prompts from the authors' release, so the nominal coverage has no guarantee here.

[All aggregate results](numbers/fixed-choice.json) · [Interval and mixture calculations](choice_scores.py) · [Offline verifier](verify_choice.py)

### Grades and generated outcomes

| Method | Per rating | Equal sources | RoboArena | OXE | Generated hits | Generated TN | Unanswered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reward-R1 | 0.5334 | 0.4409 | 0.7130 | 0.4353 | 133/196 | 451/604 | 0 |
| JevAny mode | 0.5924 | 0.5252 | 0.7410 | 0.5112 | 149/196 | 419/604 | 0 |
| JevAny median | 0.5532 | 0.5046 | 0.6660 | 0.4915 | 122/196 | 479/604 | 0 |
| Mixture median | 0.5302 | 0.4363 | 0.7130 | 0.4304 | 133/196 | 452/604 | 0 |
| JevAny interval | — | — | — | — | 34/196 | 164/604 | 584 |

The [v0.4 report](https://huggingface.co/SimpleJev/JevAny-Robotics-4B-LoRA/blob/7d02d8f62be529779be0f2f1bb348a2a36636a87/eval/roboreward.md) gives 0.373 mean absolute error per rating and 0.309 with groups weighted equally for the modal digit. Our five-option, 33-picture transfer gave 0.5924 and 0.5252. The card describes full media from derived clips. Feeding every raw decoded frame would be a different choice. Of the 2,551 source videos in our evaluation, 2,126 decoded to more than 32 frames, with a median of 186. We could not establish an exact match to the original clip-construction and question pipeline. **The table measures our fixed transfer protocol.** It cannot be used to dispute the reported checkpoint scores.

On the 2,831 public ratings, the modal error exceeded Reward-R1 by 0.0590. The paired 95% interval using connected families was [0.0215, 0.0977]. The interval over grades included the released label in 2,718 cases. It reduced to one grade on 457 ratings (16.1%) and that grade was correct on 436 of them (95.4%). The interval does not supply a single point estimate for every rating. On generated clips we count an unanswered question in its original denominator and show the number left open.

### Timing on the same late camera clips

| Method | Success hits | Timeout TN | Unanswered ends | Both yes | Exact change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reward-R1 | 227/506 | 86/94 | 0 | 200 | 27/506 |
| JevAny mode | 452/506 | 79/94 | 0 | 437 | 15/506 |
| JevAny median | 437/506 | 83/94 | 0 | 419 | 18/506 |
| Mixture median | 229/506 | 86/94 | 0 | 200 | 29/506 |
| JevAny interval | 198/506 | 44/94 | 358 | 166 | 0/506 |

The main distinction was between recognizing the ending and recognizing when it happened. JevAny's most likely grade gave 452/506 hits and 79/94 correct timeouts, or 86.69% balanced accuracy. It was positive at both instants in 437 of the 506 successful attempts, negative at both in 48, correct at both in 15 and reversed in six. Taking the median recovered 18 changes. The fixed mixture with Reward-R1 recovered 29, versus 27 for Reward-R1 alone.

The selective rule had no errors on the 242 endings it answered. That covered 198/506 successes and 44/94 timeouts, below the required 80% for each class. It also gave 176 individual false positives one command before the end across the 600 episodes. Of the 506 success pairs it left 340 incomplete and answered yes twice on the other 166. It never called the exact change. An accurate selective estimate on the final frame can be a poor timing test.

The [timing ceiling](COLLISIONS.md) considers every possible mapping of the emitted ratings. The [learned combination](MIXTURE.md) tests continuous scores on held-out tasks.

## Repeating the public comparisons

The offline verification needs only the aggregate records. A GPU replay needs local snapshots. Run the following from the directory containing this file. We used Linux, Python 3.11, an A100 40 GB, PyTorch 2.10.0 with CUDA 12.8, torchvision 0.25.0, Transformers 5.26.0, Accelerate 1.16.0, Pillow 13.0.0, PyAV 18.1.1, SciPy 1.17.1 and NumPy 2.3.5. Use a separate environment from the pinned simulator. These downloads are optional and large. The media and model files are not distributed here.

```bash
# Set this to a data directory outside the repository.
export DATA=/path/to/datasets-and-models
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ["DATA"])
for name, repo, rev in [
    ("sft", "teetone/RoboReward-8B", "3a185b4fce2b1253643105be1f234ae618b9732f"),
    ("r1", "pkulium/RoboReward-R1", "f6183d3fb865899539bc6454846c77bdc1eb17b4"),
]:
    snapshot_download(repo, revision=rev, local_dir=root/name,
                      allow_patterns=["*.json","*.jinja","*.txt","*.model","*.safetensors","README.md","*.tiktoken"],
                      ignore_patterns=["batch_utils/*","eval/*","trainer_state.json","args.json","PROVENANCE.json"])
for name, repo, rev, files in [
    ("reward", "teetone/RoboReward", "469b9af76e8539e8d2ac553b081307738fd92ca5", ["test/*"]),
    ("generated", "HuggingFriends/RoboJudge-Bench", "5bf1a325326ac73602730c05f0f7d3d5ca28e6c6",
     ["data/test.jsonl","*.mp4"]),
    ("world", "ACERobotics/WorldFailBench", "ea0776850e3b5322932e4f25c9dae67c300d1075", ["dataset.tar.gz"]),
]:
    snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=root/name, allow_patterns=files)
PY

# Optional reuse check against the public Hub's metadata.
python check_public_splits.py --fetch-index

# This reads each manifest and checks a decoded clip. Model files are not needed.
python replay_ratings.py reward --data "$DATA/reward" --check-only
python replay_ratings.py generated --data "$DATA/generated" --check-only
python replay_ratings.py world --data "$DATA/world/dataset.tar.gz" --check-only

# For a GPU smoke run add --limit 8. A smoke run returns counts only.
export HF_HUB_OFFLINE=1
python replay_ratings.py reward --data "$DATA/reward" --sft "$DATA/sft" --reasoning "$DATA/r1"
python replay_ratings.py generated --data "$DATA/generated" --sft "$DATA/sft" --reasoning "$DATA/r1"
python replay_ratings.py world --data "$DATA/world/dataset.tar.gz" --sft "$DATA/sft" --reasoning "$DATA/r1"
```

The benchmark command prints grade metrics and paired resampling results. The two binary commands print confusion tables with columns for unanswered, negative and positive, plus balanced accuracy with no credit for missing answers. Batch shape, library versions and GPU can change individual generations. These public checks do not reconstruct the private simulator videos.

### Replay the five-option comparison

Use an isolated environment and review the [adapter license](https://huggingface.co/SimpleJev/JevAny-Robotics-4B-LoRA/blob/7d02d8f62be529779be0f2f1bb348a2a36636a87/LICENSE) before downloading. The same `DATA` directory as above must already contain RoboRewardBench, RoboJudge-Bench and the Reward-R1 snapshot. The [replay script](replay_choice.py) runs the two models sequentially. It prints aggregate ordinal metrics and paired intervals for the reward data, or binary tables and strict balanced accuracy for generated clips.

We imported the inference modules directly from the pinned repository. We verified that all eleven Python files that we packaged locally and the license were byte-identical to the upstream files. The package declares Python 3.12 or newer for installation. In our existing Python 3.11 inference environment, the modules we used loaded by source path without installing the package or invoking its server. We used PEFT 0.22.0, Pydantic 2.14.4 and safetensors 0.8.0 with the versions above. This does not establish compatibility of the whole package on 3.11.

```bash
python -B replay_choice.py generated --data "$DATA/generated" --check-only
python -B replay_choice.py reward --data "$DATA/reward" --check-only

git clone --filter=blob:none --no-checkout https://github.com/BruceSheng1202/JevAny "$DATA/JevAny"
git -C "$DATA/JevAny" checkout --detach c99c5bd88c471c0c1aa5adebba6646731f0d0b46
export PYTHONPATH="$DATA/JevAny${PYTHONPATH:+:$PYTHONPATH}"

HF_HUB_OFFLINE=0 python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
from choice_reader import BASE, REVISION, ADAPTER, ADAPTER_REV

for folder, repo, revision in [("base4", BASE, REVISION), ("adapter4", ADAPTER, ADAPTER_REV)]:
    snapshot_download(repo, revision=revision, local_dir=Path(os.environ["DATA"])/folder,
                      allow_patterns=["head.pt", "*.safetensors", "*.jinja", "*.txt", "*.json", "*.model", "*.tiktoken"],
                      ignore_patterns=["training_*", "eval/*", "trainer_state.json", "args.json", "PROVENANCE.json"])
PY

export HF_HUB_OFFLINE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
python -B replay_choice.py generated --data "$DATA/generated" \
  --base "$DATA/base4" --adapter "$DATA/adapter4" --limit 8
for panel in reward generated; do
  python -B replay_choice.py "$panel" --data "$DATA/$panel" \
    --base "$DATA/base4" --adapter "$DATA/adapter4" --reasoning "$DATA/r1"
done
```

Our replay of the public data loader matched the video hashes and instructions for all 2,830 distinct RoboRewardBench queries and all 800 generated clips. The first eight decoded frame arrays on each panel matched the original preprocessing exactly. The 2,831-row report includes two ratings of a shared question. On a separate inference replay of the first eight generated and first eight reward-benchmark questions, all 16 modal decisions matched and the largest absolute difference in the five logits was zero.
