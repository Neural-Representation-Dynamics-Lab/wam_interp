# Checks on other video datasets

Three tests ask different questions. A successful finish tells us whether an executed task worked. Plausibility concerns the physical events in a video. Preference concerns which attempt a person would pick. A useful answer to one question does not settle the others. All annotation data below came with their respective releases. No new person labeled E6 videos.

These follow-ups were designed after seeing the result on [RoboJudge-Bench](BENCHMARKS.md). Each kept the pretrained checkpoint and the rule for reading its scores fixed. Treat them as external diagnostics. We have no proof that foundation-model training excluded the videos. Released annotations, external videos and individual ratings are omitted from this repository.

## Executed outcomes on WorldFailBench

[Zhang et al., WorldFailBench](https://huggingface.co/datasets/ACERobotics/WorldFailBench/tree/ea0776850e3b5322932e4f25c9dae67c300d1075) provide rollouts under perturbations where policy success rates differ. We use the LIBERO boundary subset of the Apache 2.0 release. The experiment asks about the outcome of an observed attempt. The original benchmark asks world models to predict what will happen, so its published scores answer a different question.

- **Unit**

  Five task and scene combinations, 60 paired settings, two variants per pair and ten attempts per variant. We verified all 120 success totals against the metadata. The variant with the lower success rate can still contain successful episodes.
- **Repeated pixels**

  There are 1,103 distinct video byte strings among 1,200 attempts. All assigned outcomes remain in the main denominator. A sensitivity analysis weights each byte-identical family by one in total. The JSON includes conflicts among identical inputs. The last stored frame can precede the action that triggers success.
- **Inputs**

  The upright front camera is 256 pixels square. We resize it to 128 pixels square with bicubic interpolation. The temporal reader sees the first frame and the frames eight, four and zero samples before the last one. The single-image comparison sees the last frame. A repeated-first-image comparison tests what the starting appearance alone provides. We use the original task requirements and require them all to hold. Knowing which side is more successful and using outcomes of other trials on that side are privileged diagnostics.
- **Measures**

  Strict balanced accuracy is half the sum of correct positives divided by all positives and correct negatives divided by all negatives. Unanswered questions earn no credit. We compare the locked reader to v01 on identical attempts. We also report outcomes by task, perturbation dimension and side. For each pair, compare the observed success-rate gap to the range of gaps possible after resolving any unanswered predictions. There are only five base scenes.
- **Within one variant**

  Form every observed success and failure pair from the same variant. Credit the reader if it scores the success higher, with half credit for a tie. A local continuous score uses the smallest calibrated margin across the required conditions. Average within a variant before averaging eligible variants. This prevents a judge from getting credit just for recognizing which camera setting usually succeeds.
- **Whole video**

  Give the native instruction-alignment rubric just the instruction and video. One inference per distinct video and command supplies both the emitted score and the expected digit. Remap repeats before evaluation. Compare the two ordering credits within variants. An unavailable comparison earns half credit, with bounds reported separately. For a binary diagnostic, round to the nearest integer with ties to even and count 5 as complete. This threshold differs at exactly 4.5 from the plausibility diagnostic below.

The supplied movies are upright, but the fixed fixtures appear on the opposite side of the image from the local training views. We discovered this after seeing the results below. We retained the original comparison and added [a paired correction using opening images](ENDINGS.md). The original locked reader went from 49.91% to 68.95% BA after alignment. The pretrained video judges received the original movies throughout.

### End-of-attempt decisions

The four adapted pretrained readers received 2,100 one-requirement questions each, using the last image and the [prompts chosen on development data](PRETRAINED.md). A task counts as complete only if all its requirements are positive. RoboJudge also receives a separate whole-video test, listed as alignment. The first four count columns give correct positives, false positives, correct negatives and false negatives. The final column averages the five task-specific balanced accuracies.

| Reader | TP | FP | TN | FN | Unanswered | Strict BA | Equal tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v01 | 0 | 0 | 558 | 642 | 0 | 50.00% | 50.00% |
| Locked | 0 | 1 | 557 | 642 | 0 | 49.91% | 49.93% |
| Locked, abstaining | 0 | 0 | 539 | 631 | 30 | 48.30% | 48.71% |
| Molmo3 | 219 | 63 | 495 | 423 | 0 | 61.41% | 60.69% |
| RoboJudge | 86 | 6 | 552 | 556 | 0 | 56.16% | 55.46% |
| Qwen3-VL | 98 | 8 | 550 | 544 | 0 | 56.92% | 55.91% |
| Flora NF4 | 135 | 7 | 551 | 507 | 0 | 59.89% | 58.65% |
| v01, opening | 0 | 0 | 558 | 642 | 0 | 50.00% | 50.00% |
| Locked, opening | 0 | 0 | 558 | 642 | 0 | 50.00% | 50.00% |
| Abstaining, opening | 0 | 0 | 558 | 642 | 0 | 50.00% | 50.00% |
| Alignment, emitted | 162 | 20 | 538 | 480 | 0 | 60.82% | 62.71% |
| Alignment, expected | 162 | 20 | 538 | 480 | 0 | 60.82% | 62.71% |
| Other nine trials | 517 | 173 | 385 | 125 | 0 | 74.76% | 73.90% |
| Given higher-success side | 447 | 153 | 405 | 195 | 0 | 71.10% | 71.46% |

The locked reader made a single positive call and it was wrong. Yet its continuous margin ranked successes above failures within the same setting with 62.70% credit, against 54.68% on opening images. The single-frame v01 gave 73.89% on the ordering and zero positive calls. The [subsequent orientation check](ENDINGS.md) explains why these original results require particular caution.

Molmo3 recovered 219 of 642 successful endings, the most of the four adapted readers, and falsely accepted 63 of 558 failures. Two controls have access to outcomes unavailable to a reader. One predicts success when at least five of the other nine attempts at this setting succeeded. The other predicts success for every attempt on the side of each perturbation pair with the higher success rate. Both outperform the image readers here, but neither identifies which individual attempt succeeded within a setting. The first can even rank a success below a failure because each attempt is excluded from its own reference set. [All outcome tables, duplicate sensitivities and perturbation groups](numbers/external-outcomes.json)

### What can a rating tell us about completion?

RoboJudge produced a valid alignment score for all 1,103 distinct movies. Within variants, reading the full grade distribution improved ordering credit from **80.09% to 83.77%**. It gave more credit in 46 variants and less in 18, with 28 unchanged. Yet at the completion threshold both approaches returned **162 true positives, 20 false positives, 538 true negatives and 480 missed successes**. Each recovered 25.23% of 642 successes and achieved 60.82% balanced accuracy. A useful ranking still leaves most successes undetected. [Whole-video scores and ordering counts](numbers/video-outcomes.json)

### Does treating repeated movies as dependent change the result?

The 1,200 records contain 97 videos that appear twice under different setting pairs. No copy has contradictory outcomes. In this follow-up we connected any two setting pairs sharing identical movie bytes and treated every connected group as one resampling unit. The 60 setting pairs form 50 groups within five tasks. Of these, 42 contain one setting pair, six contain two, and two contain three. We retain all the observations when computing scores. This changes the uncertainty calculation.

We compared 1,718 success–failure pairs across 92 variants in which both outcomes occurred. Each variant has equal weight, so the overall score is the mean of the 92 within-variant fractions. Ties receive half credit. Where either ranking is missing we give both half credit. The following comparison was designed after inspecting Reward-R1 totals. We drew 10,000 paired samples of connected groups within task, then separately drew tasks. Inference beyond the five tasks remains uncertain.

For **Reward-R1**, the conditional mean of the grade probabilities improved within-variant ordering credit from **78.21% to 82.54%**. The entire gain of 4.33 points [1.93, 7.06] came from the 567 tied pairs. The mean ranked 352 correctly and reversed 215. It changed no other order. The task-resampling interval was [0.34, 10.41] points. These are ordering comparisons. The fixed grade-5 decision rule still made 83 false-positive calls and missed 319 successes on the 1,200 attempts.

For **RoboReward-8B**, the same comparison went from 78.64% to 86.96%, a gain of 8.32 points [5.39, 11.52]. The expectation broke 673 ties, 468 correctly, and reversed three previously correct comparisons. RoboJudge alignment gained 3.68 points [0.89, 6.66]. The whole-task intervals were [2.98, 16.32] and [1.12, 6.49] respectively.

At the fixed grade-5 threshold, Reward-R1's balanced accuracy exceeded RoboReward's by 14.36 points. The interval was [10.34, 18.41] over connected settings and [0.66, 28.66] over five tasks. The difference between the locked image reader and v01 was −0.09 points [−0.29, 0.00] on the original camera orientation. None of these comparisons corrects for the camera convention.

[Connected-group sums and sensitivity intervals](numbers/linked-settings.json) · [Grouping code and local resampling](verify_groups.py) · [Completion cutoffs for the same clips](EPISODES.md)

## Physical violations on RP-Bench

[RoboProbe, RP-Bench (2026)](https://huggingface.co/datasets/RoboProbe/RPBench/tree/cebe51dac746d7d8001986948e6aa90725e20daa) releases annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Videos retain their [source-specific terms](https://huggingface.co/datasets/RoboProbe/RPBench/blob/cebe51dac746d7d8001986948e6aa90725e20daa/LICENSE.md). We derive joint violation indicators and aggregate results. The judge sees pixels alone and uses its physical-adherence rubric.

Of 891 clips, 130 are reference controls. The primary reliability check uses generated videos with all five flags observed, clear uncertainty flags and no agent mismatch. An adverse outcome means at least one violation of contact, persistence, solidity, robot shape or object shape. Of the 634 eligible clips, 577 contain a recorded violation. A system marking everything as a violation would get 91.0% of clips right while distinguishing no pair.

Within each common starting scene, compare every clip without a recorded violation to each clip with one. The former should score higher. **Only 28 starts supply both outcomes**, giving 102 comparisons. Average the comparison credits within each start and then across starts. Credit ties and missing comparisons at one half. Resample the 28 starts together across the two methods 10,000 times with NumPy seed 202612173. A separate classification diagnostic accepts a clip with an integer 5 or expected score of at least 4.5. Report how many accepted clips still contain a violation. We also vary the included flags, treat uncertain examples separately and inspect the influence of generators.

**The grade distribution did not reliably improve the main comparison.** The judge returned valid scores on all 891 clips. Among the 102 matched comparisons, the integer picked the clip without a recorded violation 39 times, tied 44 and reversed 19. The conditional mean picked it 58 times and reversed 44. After equal weighting of the 28 starts, the change was −2.53 points [−10.42, +5.36]. Each rule accepted 13 of the 634 eligible videos as physically plausible. Nine of those 13 still contained a violation under the benchmark labels.

| Clips included | Videos | Starts with both labels | Comparisons | Integer | Expected | Change in points [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Five checks, strict | 634 | 28 | 102 | 60.86% | 58.33% | −2.53 [−10.42, +5.36] |
| All known five-check outcomes | 640 | 29 | 107 | 60.34% | 58.62% | −1.72 [−9.63, +6.18] |
| Contact, persistence and solidity only | 754 | 115 | 596 | 64.06% | 67.83% | +3.77 [+0.72, +6.78] |
| All known outcomes plus references | 770 | 130 | 605 | 64.53% | 70.13% | +5.60 [+2.15, +8.99] |

The first row excludes explicit uncertainty and agent mismatch. The second includes these clips when all five indicators are present. The third requires three observed indicators and excludes uncertainty for those three. The last includes 130 reference clips, all without a recorded violation. Adding them changes which comparisons are available. Dropping one generator at a time moved the main difference between −5.90 and +2.08 points. The positive secondary results therefore answer different questions. [All regimes, per-violation checks and exclusions](numbers/physical-transfer.json)

## Preference for one attempt over another

We use the [Rapidata robot-manipulation benchmark, Vikat et al. (2026)](https://huggingface.co/datasets/Rapidata/image-to-video-robot-manipulation-human-feedback-benchmark/tree/5320c25548ae6bc560a9e50b7c3e08157c2dd5e3) with videos from [Jang et al., DreamGen (2025)](https://arxiv.org/abs/2505.12705). Both are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We aggregate existing weighted preferences for instruction following. The pinned [citation supplied by the authors](https://huggingface.co/datasets/Rapidata/image-to-video-robot-manipulation-human-feedback-benchmark/blob/5320c25548ae6bc560a9e50b7c3e08157c2dd5e3/README.md) identifies that release. We use no individual voter data.

The released table has 40,455 comparisons from 126 inputs, 125 distinct instructions, 26 generators and 3,256 clips. Every score is computed from a single clip and its requested action. The judge does not see the competing video, its generator or the outcome of the vote. A comparison chooses the higher score and earns the fraction of weighted votes supporting the choice. A tied or missing choice earns one half. We also give a version using the majority choice alone.

The primary contrast is the expected-digit score minus the emitted score, averaged within input and then equally across inputs. Resample inputs in the object, behavior and environment categories jointly for both methods 10,000 times using NumPy seed 1712051. Resampling distinct instructions and omitting generators test sensitivity to repeated material. A comparison with generator averages uses the generator’s judge scores on other inputs. It measures how much of the result is consistent with a persistent generator ranking. A preference between two failed attempts need not imply success in either one.

All **3,256** files decoded, each with 20 selected frames including the first and last. All were byte-distinct, all produced valid grades, and no byte match appeared in the checked RoboJudge training and benchmark files. That test cannot detect alternate encodings or pretraining overlap.

| Comparison | Inputs | Grade | Expected grade | Difference, points [95% interval] |
|---|---:|---:|---:|---:|
| Weighted vote share | 126 | 58.79% | 61.79% | +3.00 [2.58, 3.44] |
| Majority vote | 126 | 63.09% | 68.39% | +5.30 [4.54, 6.09] |
| Behavior, weighted | 47 | 58.11% | 60.70% | +2.59 [1.89, 3.31] |
| Environment, weighted | 29 | 58.39% | 61.05% | +2.67 [1.68, 3.68] |
| Object, weighted | 50 | 59.67% | 63.24% | +3.57 [2.94, 4.22] |

The expected grade broke 21,214 of 21,224 ties. It picked the majority choice 12,755 times and the other clip 8,459 times. **No previously decisive comparison reversed.** The weighted gain was positive on 114 of 126 inputs. The paired interval resampling 125 distinct commands was [2.56, 3.45] points. Leaving out any one generator gave gains from 2.90 to 3.15 points.

A control that never sees the two clips in question earned **62.96%** of weighted votes. It picked the generator with the higher mean expected grade on other inputs. Scoring the actual clips earned 1.17 points less [−1.91, −0.44]. That control has access to generator labels and many other videos. Its strong performance cautions against interpreting the overall agreement as evidence that the judge recognizes each depicted action. [Vote analysis and sensitivity checks](numbers/preference-transfer.json)

### Same two generators, different inputs

We asked a follow-up question **after** seeing the generator control above. Suppose generator A beats B on one input and loses to B on another. Can the judge tell on which input A did better relative to B? A system assigning a fixed quality score to each generator will always tie on that question.

We matched inputs in the same category and kept the same two generators. On each input we took A’s share of weighted votes against B and the difference of their judge scores. Credit is one when the larger score difference and the larger vote share are on the same input. Either tie earns half, with an absolute tolerance of 10⁻⁹. Every comparison uses four distinct videos. Swapping A and B leaves the credit unchanged. No score was fit to these data.

| Matchups | Comparisons | Grade | Expected grade [95% interval] | Gain, points [95% interval] |
|---|---:|---:|---:|---:|
| All | 860,264 | 59.00% | 61.03% [59.98, 62.07] | +2.03 [1.59, 2.51] |
| Majority switches | 295,492 | 63.16% | 66.64% [64.80, 68.46] | +3.47 [2.71, 4.31] |

The judge tracked **some relative changes** even when a fixed generator ranking could not help. Identifying both winners was harder. When the majority switched, the expected scores picked both correctly in 114,706 cases (38.82%), picked the wrong one twice in 39,535, favored the same generator twice in 141,099 and tied at least once in 152. For example, widening A’s lead from one to two points can rank the shift correctly even if people preferred B on the first input.

The comparisons overlap across **2,712 input pairs from just 126 inputs**. We resampled whole inputs within category 10,000 times (seed 19122026), weighting each distinct pair by the product of its two multiplicities. We never compared an input with itself. Dropping one generator at a time gave all-comparison gains of 1.92 to 2.11 points. Removing both inputs with the repeated instruction gave 2.03 points. An independent grouping by generator pair recovered every category’s joint counts. These exploratory intervals are conditional on this generator set. Shared scene difficulty, composition and movement can affect both votes and scores. The contrasts do not establish a binary outcome or isolate task semantics.

[Matched counts](numbers/within-generators.json) · [Score and resampling code](preference_match.py) · [Arithmetic checks](verify_matchups.py)

## Optional input and inference checks

Use the pinned versions above, with the original file names. Obtain data according to the corresponding source terms. [BENCHMARKS.md](BENCHMARKS.md) describes the model directory and inference file. Use PyAV, NumPy and Pillow for the WorldFailBench check and PyArrow for the preference table.

```bash
# The archive is dataset.tar.gz from the pinned WorldFailBench revision.
python world_data.py "$WORLD_ARCHIVE"
python replay_transfer.py rp --benchmark "$RP" --check-index
python replay_transfer.py rapid --benchmark "$RAPID" --check-index
```

The RP directory needs `annotations_891.csv` with the corresponding `videos/` directory for inference. The Rapidata snapshot needs its `data/` shards. These optional GPU commands repeat the primary paired score calculations. They require local videos. Adding `--fetch-rapid` to the second command explicitly requests downloads of missing public MP4s.

```bash
python replay_transfer.py rp --benchmark "$RP" --inference "$ROBOJUDGE_INFERENCE_PY" --model "$ROBOJUDGE_MODEL"
python replay_transfer.py rapid --benchmark "$RAPID" --cache "$RAPID_MEDIA" \
  --inference "$ROBOJUDGE_INFERENCE_PY" --model "$ROBOJUDGE_MODEL"
```

These tools cover the public metadata, one input reconstruction and paired primary calculations. They do not train a new model or reproduce the private E6 captures. Offline arithmetic checks on the published counts need no videos.
