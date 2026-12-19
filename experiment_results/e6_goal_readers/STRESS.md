# How much visual evidence is enough?

The most informative comparison here holds the robot pose fixed. Moving one object or changing one joint flips a simulator requirement. A reader that keys on the gripper alone will have trouble telling these two images apart. We keep large changes separate from tiny changes across a physical threshold.

![Accuracy of six image readers on large changes and on changes close to a physical threshold](figures/fixed-arm.png)

## A controlled comparison of training examples

We reused archived simulator pairs for LIBERO demonstration IDs 38–49 from all ten tasks. We verified that the stored robot coordinates matched exactly across each pair and exactly one task requirement changed. These are pairs of states. They do not establish the existence of a physically feasible path between them. No policy was asked to act on these edits.

There were 622 position changes and 98 joint changes, from 116 of the 120 available demonstrations. An additional 113 pairs came from bisecting a change near the simulator decision boundary. Two near-boundary pairs had **identical decoded images but opposite labels**. We kept them in the denominator. None of the 833 probes had an exact decoded-image match in the checked training pool. Visual similarity with training examples is still possible.

All rows in the following table use the same single-picture architecture. Training data come from the earlier, separate control bank. The matched variants v01, v21, v22 and v23 share the initial seed and basic objective. [Training details](METHODS.md) and [all numeric results](numbers/pose.json) include the other losses and repeat seed. Some of the older boundary behavior was known, so these are explanatory checks.

| Reader | Correct on both sides of a large change | Gain over v01, percentage points [95% interval] | Strictly ordered | Other answer changed out of 684 | Both correct near the boundary |
|---|---:|---:|---:|---:|---:|
| v01, original | 228/720 | Reference | 588/720 | 56 | 0/113 |
| v22, short rollouts | 238/720 | +1.39 [−0.70, 3.55] | 585/720 | 59 | 0/113 |
| v21, fixed-arm pairs | 623/720 | +54.86 [52.54, 57.25] | 720/720 | 31 | 17/113 |
| v23, both sources | 648/720 | +58.33 [56.09, 60.66] | 720/720 | 25 | 17/113 |
| v24, both plus auxiliary losses | 652/720 | +58.89 [56.40, 61.40] | 720/720 | 11 | 17/113 |
| v25, second seed of v24 | 637/720 | +56.81 [54.33, 59.28] | 720/720 | 7 | 17/113 |

The 95% intervals use 10,000 paired resamples of the twelve source demonstrations within each task. All pairs derived from one demonstration travel together. There are 684 large-change pairs with another requirement whose truth did not change. If the reader changes that other answer, we count a flip even when it gets the edited requirement right. An unchanged answer can still be wrong.

**Training on fixed-arm pairs accounts for most of the gain.** With those examples alone v21 corrected 402 errors made by v01 and introduced seven. Adding the short rollouts alone corrected 36 and introduced 26. For v23 the number of pair errors fell from 492 to 72. Its score was strictly higher on the positive side for all 720 large changes, but the same cutoff could still place both pictures on one side. On small changes v23 strictly ordered 41/113 pairs and classified both sides correctly on 17. Training examples of large changes did little to settle fine thresholds.

The primary reader selected on development has a temporal input. For this additional diagnostic it received the same reference image for both members of each pair and three copies of each respective endpoint. It got both sides right in 572/720 large changes and 18/113 near-boundary pairs. Padding the history changes its input distribution. These numbers do not justify replacing the primary reader with the best probe result.

## Transitions on restored demonstrations

We rendered the same 120 demonstration sequences under two appearances, giving 240 views. These images test the readers on simulator truth. They overlap the source trajectories of the fixed-pose checks above and do not supply a second independent population. The [detailed results](numbers/restored.json) include ordinary and shifted renders, copies of the current state and every candidate.

| Test | Single image, v01 | Locked reader | Locked with abstention |
|---|---:|---:|---:|
| Wrong answers / answered, regular windows | 421/15,734 | 253/15,734 | 73/15,176 |
| False positives / misses among answers | 36 / 385 | 28 / 225 | 2 / 71 |
| Correct on both sides, adjacent pairs | 160/430 | 168/430 | 92/430 |
| Correct on both sides, center masked | 131/430 | 132/430 | 59/430 |
| Both opposing questions correct on the same input | 309/406 | 319/406 | 208/406 |

The 15,734 regular questions came from 8,136 observed intervals after counting both appearances. Of 430 adjacent changes the locked reader ranked 419 correctly, tied once and reversed ten. It answered both binary questions correctly for 168 pairs. Masking the central 48 × 48 pixels reduced this to 132. The abstention rule skipped 558 regular questions. We give no credit to an unanswered pair. This explains why a lower error count among chosen answers need not help at the transition.

## Do the errors come from a late positive or an early alarm?

The simulator stops the policy evaluation at first success. The archived demonstrations often continue. We used these extra pictures to move the negative and positive observations separately, while keeping the demonstrated trajectory fixed. This is a diagnostic on the timing of the **measurement**. The benchmark still ends at its original time.

![Change in the reader’s paired accuracy with one or both images farther from the transition](figures/timing-gap.png)

We used an earlier bank of four renders per demonstration, ordinary, camera, background and lighting, reusing trajectories 38–49 from each task. We verified matching dynamic states and dense truth tables across all four renderings. The reset seeds differ from those of the preceding two-appearance test. This matters for the placement of fixtures. We retained the labels of each environment and did not pool the two experiments. [Reset check](FIXTURES.md)

For each requirement and separately for the whole instruction, define T as the first time it holds. Require eight prior negatives, T ≥ 9, and no reversal through T+8 inclusive. Of 228 requirements, 12 were true at the opening, two never held and 20 changed back, leaving **194**. Of 120 whole instructions, two never held and 11 changed back, leaving **107**. All eligible transitions had sufficient follow-up. This restriction deliberately favors stable completions. At the original adjacent pair, before excluding reversals, v24 was correct on both sides in 307/856 requirement pairs and 144/472 whole-task pairs.

The reader gets one 128 × 128 front view at a time without the clock or other picture. Both decisions must be correct. We used three frozen networks in float32 with the development cutoffs. The 7,572 queried views included 7,480 distinct decoded images. None matched the checked training images exactly. We chose v24 as the main example because it had the highest count in the earlier fixed-pose comparison among these three readers.

| Reader | Decision | T−1 and T | T−1 and T+8 | T−8 and T | T−8 and T+8 |
|---|---|---:|---:|---:|---:|
| v01 | Requirement /776 | 301 | 412 | 397 | 503 |
| v23 | Requirement /776 | 309 | 401 | 455 | 539 |
| v24 | Requirement /776 | 301 | 392 | 460 | 542 |
| v01 | Instruction /428 | 137 | 190 | 165 | 215 |
| v23 | Instruction /428 | 149 | 199 | 186 | 232 |
| v24 | Instruction /428 | 141 | 196 | 196 | 243 |

For v24, moving the negative observation earlier helped more than moving the positive later on individual requirements. The difference was **8.76 percentage points** [3.19, 14.67]. This asymmetry did not carry over to the whole instruction. Both changes helped by 55/428 and the difference was 0.00 points [−6.92, 7.24]. Across the same 428 pairs, keeping T−1 fixed and delaying the second picture by 0, 1, 2, 4 and 8 commands gave 141, 172, 181, 185 and 196 correct pairs. Waiting accounts for some of the errors.

With both observations farther away, v24 gained 23.83 points [18.46, 29.48] on the entire instruction. Requiring the **same transition** to be classified correctly in every appearance reduced that wider-gap count to **31/107**. Even late pictures from stable trajectories do not support reliable automatic judgments across all appearances. The conclusions also hold descriptively when restricted to the 93 stable whole-task changes whose demonstration histories matched across reset seeds. The four counts on those 372 pairs were 128, 178, 177 and 220.

Intervals resample 12 demonstrations per task with replacement 10,000 times. The four appearances, requirements, offsets and readers stay together within each demonstration. Comparisons are exploratory. [All timings, counts, task totals and intervals](numbers/asymmetric.json) · [Checks from the sixteen possible response patterns](verify_lag.py)

## A check on public LIBERO videos

The official RoboJudge test release contains no LIBERO source. For an additional diagnostic we used the [RoboJudge training release](https://huggingface.co/datasets/HuggingFriends/RoboJudge-Train/tree/7ba7a753d5c4644bbcc0a926cc1e7a46678aa54b), with no fitting on its annotations. We evaluated **our simulator-trained readers only**. No score here is an independent evaluation of RoboJudge. We retained 383 generated videos for seven canonical instructions and one reference demonstration for each of 41 scene identifiers. There were 420 unique files among the 424 records. Four byte-identical pairs occurred under different task commands. No video bytes matched the 800 official test clips. These checks and the sensitivity analyses are in [the transfer data](numbers/public-libero.json).

We took the first picture, the last picture and frames four and eight samples before the last picture. A video sample need not equal a simulator action. We kept the full field in the original orientation and resized to 128 × 128. Only 90 of the 383 generated videos were square. The locked reader declared the whole instruction satisfied on just **one of the 41 final reference frames** and three of the 383 generated endpoints. The last visible instant in these clips need not coincide with simulator success. Neither reference status nor a high instruction-alignment rating supplies a binary goal label.

For 26 scenes with both a top-rated video and a rating of 1 or 2 there were 211 such comparisons. Equal-scene ordering credit with half ties was 0.678 from the endpoint and 0.670 from the opening. The change was +0.008 with a 95% scene-resampling interval of [−0.114, +0.129]. This check gives little evidence of a gain over information in the opening scene. It argues for keeping in-domain imagined success unresolved.

A later [camera alignment check](ENDINGS.md) changed the ordering result on the same 26 scenes. Initial images in the two releases often used opposite left–right conventions. The later check retained both orientations and found that alignment improved the endpoint-versus-opening contrast. Neither view supplies verified completion labels.
