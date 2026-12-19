# Can a video judge tell two outcomes apart?

Each test below has its own target. A correlation with a reviewer's five-point rating, a preference between two attempts and the exact instant of a simulator transition answer different questions. We collected no new human judgments. The external checks use annotations already released by the dataset authors.

## Reading the score distribution

We used the [RoboJudge-9B checkpoint](https://huggingface.co/HuggingFriends/RoboJudge-9B/tree/54b5fd7b93e0288bc91a8827af03b72eec7ffad1) and the [authors' physical adherence and instruction alignment prompts](https://github.com/Sphere-AI-Lab/RoboJudge/blob/db6c2b7bd8e447ad1e21a63a48c5e26e816811e2/code/inference.py). The model generated its response greedily. At each step we retained the logits of the five single-token digits. We located the score by matching the unique JSON key, the generated digit and its complete preceding text. We checked that the decoded digit maximized its five logits.

For each video and dimension, we compared the emitted integer to the mean of the five permitted ratings, weighted by their conditional token probabilities. For logits `z` at that position the second score is

```text
p(k) = exp(z[k] - max(z)) / sum_j exp(z[j] - max(z))
rating = sum_k k p(k)          k, j in {1, 2, 3, 4, 5}
```

This is conditional on the one generated prefix. It does not average over other possible explanations. There is no second call, fitted temperature or benchmark-trained correction. Retaining rating probabilities has precedents in [G-Eval](https://aclanthology.org/2023.emnlp-main.153/) and [Q-Align](https://arxiv.org/abs/2312.17090). The empirical question is how this choice affects this particular robot-video judge and whether it helps when the desired decision is more specific.

## RoboJudge-Bench

![Correlation changes and within-task comparisons](figures/ordinal.png)

We fixed the scoring rule locally before the full native runs, after a small format check and some three-image baselines. We knew the published benchmark scores. We did not submit to a leaderboard or publicly preregister the test. We used every video in the [pinned public test release](https://huggingface.co/datasets/HuggingFriends/RoboJudge-Bench/tree/5bf1a325326ac73602730c05f0f7d3d5ca28e6c6). All 800 clips produced valid ratings on both dimensions. Each input retained the first and final frames, with 20 to 30 distinct sampled frames. The input sequence was identical across the integer and probability calculations.

The primary comparison averages the Pearson correlations on the two axes. The [official evaluation script](https://github.com/Sphere-AI-Lab/RoboJudge/blob/db6c2b7bd8e447ad1e21a63a48c5e26e816811e2/code/evaluate.py) instead computes its overall correlation over the 1,600 stacked ratings. It accepts direct numerical scores. We ran the unmodified script on both methods and independently matched its six-decimal Pearson correlations, exact-match rates and mean squared errors. Only exact and relaxed accuracy use the rounded score.

| Target | Published r | Integer r | Expected r | Paired change and 95% interval |
|---|---:|---:|---:|---:|
| Physical adherence | 0.645 | 0.641934 | 0.652050 | +0.01012 [0.00352, 0.01678] |
| Instruction alignment | 0.775 | 0.776630 | 0.784118 | +0.00749 [0.00246, 0.01248] |
| Mean of two correlations | — | 0.709282 | 0.718084 | +0.00880 [0.00450, 0.01316] |
| Pooled ratings | 0.719 | 0.718985 | 0.727504 | +0.00852 [0.00437, 0.01273] |

The published column is from the [RoboJudge project table](https://spherelab.ai/RoboJudge/) and [paper](https://arxiv.org/abs/2610.27782). All intervals compare the two calculations in our own run. We resampled the 558 source–task groups within each source 10,000 times. We kept the videos, axes and scoring rules paired. A separate sensitivity check groups results by 547 distinct source and instruction strings. Resampling the eight sources or the 20 generators instead gave pooled change intervals of [0.00484, 0.01201] and [0.00376, 0.01322]. The source analysis has only eight independent units. The results vary by source.

**The choice of loss matters.** Pooled mean squared error fell from 0.74938 to 0.72348. Mean absolute error increased from 0.59813 to 0.60969, with paired change +0.01156 [0.00524, 0.01784]. Exact agreement after rounding changed from 755 to 757 of 1,600 ratings.

### How independent were the videos?

The [data archive](https://huggingface.co/datasets/HuggingFriends/RoboJudge-Train/blob/7ba7a753d5c4644bbcc0a926cc1e7a46678aa54b/README.md) hosts files from **both splits**. We confirmed that all 800 test video hashes are present there and that the 800 IDs, rating fields and relative media paths match the canonical `robojudge_release/test/final800.jsonl`. Counting everything in storage as training data would therefore imply complete overlap. We use only the paths explicitly referenced by the two canonical training lists. We exclude the older candidate outputs from our comparisons.

We checked all 800 test file hashes against 12,351 physical and 11,520 instruction records in the [public training metadata](https://huggingface.co/datasets/HuggingFriends/RoboJudge-Train/tree/7ba7a753d5c4644bbcc0a926cc1e7a46678aa54b). The union had 12,351 distinct paths and 12,324 distinct video hashes. One test file had a training match under a different path, confirmed by downloading the pair and comparing all bytes. Omitting that video gave a pooled change of +0.00853 [0.00438, 0.01276] on 799 videos. The complete benchmark remains the primary comparison.

All 800 test records shared a source and task-directory name with a generated training video. After lowercasing and replacing punctuation and whitespace with single spaces, 786 test instructions matched one in the training release. Directory names are a weak check of scene identity. The released files cannot establish the exact training history of the checkpoint. The results concern the released benchmark and familiar commands. They give no estimate of generalization to wholly new instructions.

### Does a better score help rank task completion?

The same release includes a separate three-level completion field. The counts for 0, 1 and 2 are 267, 337 and 196. The diagnostic below uses instruction-alignment scores to rank videos by completion. We kept the intermediate category visible. We did not treat the number as an absolute probability that the task succeeded.

| Positive versus comparator | Clips | Whole-sample AUC, integer → expected | Equal-task ordering, integer → expected | Task groups with both labels |
|---|---:|---:|---:|---:|
| 2 versus 0 or 1 | 800 | 0.8299 → 0.8553 | 0.8164 → 0.8659 | 69/558 |
| 2 versus 0 only | 463 | 0.9172 → 0.9374 | 0.9286 → 0.9643 | 28/558 |

In each eligible source–task group we compared every higher-category clip against every lower-category clip, giving ties half credit. Then we averaged over eligible groups. Among the 94 full-versus-other comparisons, the integer got 65 correct, tied 23 and reversed 6. The expectation got 81 correct and reversed 13. The equal-group gain was +0.0495 [0.0032, 0.0968]. We report this as an exploratory analysis because we had already seen the marginal result. These are repeated comparisons on the same videos. [Numerical results and sufficient sums](numbers/robojudge.json)

### Does a very likely digit make the rating reliable?

We examined this question **after** seeing the correlation and completion results. We kept exactly the same scores. The model can be very confident about how to finish a sentence without being equally reliable about what happened in the video.

For each of the four ordinal cutpoints, compare the predicted probability at or below the cutpoint with the corresponding indicator for the human rating. Square each difference and average across cutpoints. This is the [ranked probability score](https://cran.rstudio.org/web/packages/scoringutils/vignettes/scoring-rules.html) divided by four. For a point prediction it equals the absolute rating error divided by four. This comparison evaluates a distribution as a distribution, which is a different question from the accuracy of its mean.

| Axis | Mass at the emitted digit | Five-digit distribution | Error reduction [95% interval] |
|---|---:|---:|---:|
| Physical adherence | 0.16281 | 0.15455 | 0.00827 [0.00611, 0.01057] |
| Instruction alignment | 0.13625 | 0.12730 | 0.00895 [0.00648, 0.01144] |
| Pooled | 0.14953 | 0.14092 | 0.00861 [0.00691, 0.01032] |

The [confidence data](numbers/digit-confidence.json) include the sums for reconstructing the score and the results of 10,000 paired task-group resamples within source. The soft calculation improves the score, but its largest digit probability is a poor estimate of how often the model and a person agree.

- On physical adherence, 656 emissions had conditional digit probability of at least 0.90. The mean probability was 98.48%. The emitted digit matched the human rating in 278/656 cases (42.38%).
- On instruction alignment, 641 emissions cleared the same threshold. The mean probability was 98.59%. The rating matched in 344/641 cases (53.67%).
- Of 185 instruction-alignment ratings of **5** with probability at least 0.90, 133 had a human rating of 5. The benchmark’s separate completion field marked **124 complete, 58 partial and three incomplete**. Among all 205 emitted fives the split was 130 complete, 71 partial and four incomplete.

The probability above is conditional on the generated explanation and restricted to the five allowed digits. We cannot interpret it as a probability of successful manipulation. Filtering for a confident 5 still leaves 61/185 videos without full completion.

## Replay on public data

The offline checks in [verify.py](verify.py) need only Python 3.10 or newer. The optional [GPU replay](replay_robojudge.py) needs local snapshots of the model, dataset and inference file linked above, with Git LFS files materialized. Use a separate environment from the robot policies. The recorded run used Python 3.11, PyTorch 2.10.0 with CUDA 12.8, torchvision 0.25.0, Transformers 5.26.0, Accelerate 1.16.0, qwen-vl-utils 0.0.14, decord 0.6.0, NumPy 2.3.5 and Pillow 13.0.0. The model ran in BF16 with SDPA on a 40 GB A100, batches of 16 and a 1,024-token generation cap.

```bash
# From this directory, point these variables to the pinned local files.
OUT="$(mktemp -d)"
python replay_robojudge.py --model "$ROBOJUDGE_MODEL" --benchmark "$ROBOJUDGE_BENCH" \
  --inference "$ROBOJUDGE_INFERENCE_PY" --limit 16 > "$OUT/ratings.log"
python replay_completion.py --model "$ROBOJUDGE_MODEL" --benchmark "$ROBOJUDGE_BENCH" \
  --inference "$ROBOJUDGE_INFERENCE_PY" --limit 16 > "$OUT/completion.log"
python replay_check.py "$OUT/ratings.log" "$OUT/completion.log"
# Remove --limit 16 to process all 800 videos.
```

The script checks the SHA-256 of the public prompt file and test metadata. It reads prompt literals without executing upstream code. Only the video and, for instruction alignment, the task command enter the model input. The local model directory must match the linked revision. The script prints aggregate scores. Hardware, batch shape and numerical kernels can change greedy generations. A partial replay only checks the path. The published numerical comparison uses the entire sample.

### Replay check

The two replay programs use the same input order as the original analysis. We sort clips by the SHA-256 of `bench-` followed by the item identifier. Our first attempt read the dataset in file order, so the first batch contained different videos. We corrected the order and reran both scripts on the first 16 sorted videos.

All **64 completion decisions** (four prompts on 16 videos) agreed in order. Both rating series also agreed for all 16 videos on each dimension, including the expected ratings rounded to eight decimal places. The maximum absolute difference across the reported numerical rating summaries was zero. This was a second implementation on the same machine. Only those 16 videos were replayed. The [reference record](numbers/replay.json) includes the original 800-video totals and output sequence hashes for anyone repeating the full run. [Completion replay](replay_completion.py) and [output comparison](replay_check.py)

## A more specific question about completion

We used the same 800 generated clips. For each, we asked how much of the commanded task was visibly complete at the end. The answer choices were none, partial, full and impossible to judge. We used “partial” as an operational prompt for the intermediate annotation. A reviewer’s intermediate mark may also reflect ambiguity. Unanswered cases lost credit. The metric, prompts and two input pathways were written down after observing the three-image baseline, before collecting the three additional conditions.

The still-image pathway took the first, middle (lower of the two central frames) and last images and padded them to 256 pixels square. The video pathway used the native video sampler. Resolution, frame count and the model’s visual encoding all change together. A direct answer used one output token. For the description prompt the model first wrote one sentence about visible changes or missing conditions, then returned a letter within one JSON object. We used a limit of 224 tokens. All four prompts used the same instruction and the same checkpoint. The [replay code](replay_completion.py) contains the exact wording. Its arguments match those for the native benchmark above.

![Correct grades, true positives and false alarms by input and prompt](figures/completion.png)

| Input and answer | Exact out of 800 | Mean recall across three levels | No or full, exact out of 463 | True completions found out of 196 | False alarms, none + intermediate | Precision when calling complete |
|---|---:|---:|---:|---:|---:|---:|
| Three images, direct | 381 | 52.89% | 283 | 174 | 87 + 196 | 38.1% |
| Three images, describe | 429 | 52.70% | 225 | 98 | 19 + 65 | 53.8% |
| Video, direct | 470 | 63.64% | 337 | 186 | 36 + 161 | 48.6% |
| Video, describe | 499 | 62.70% | 279 | 135 | 11 + 67 | 63.4% |

**The primary comparison missed.** On the 463 clips annotated none or full, the video description and the three-image direct answer differed by −0.86 percentage points in exact accuracy [−5.71, 3.88]. The description format gained 61 correct decisions and lost 65. A middle answer earned no credit on either end category. The interval resamples task groups within source 10,000 times. This population and measure differ from the broader instruction rating.

One change at a time gives a clearer picture. Holding the direct answer fixed, the video input improved end-category accuracy by 11.66 points [8.06, 15.60]. Asking for a description with the video reduced it by 12.53 points [−16.41, −8.74]. On the full dataset, the description recovered 87 additional intermediate grades while losing 51 full and 7 no-completion grades in net terms. The resulting 29 extra correct decisions amount to +3.63 points in raw accuracy [0.12, 7.00] but −0.94 points in mean class recall [−4.11, 2.20]. These last two intervals are exploratory, computed after inspecting the counts. [All responses and matched contrasts](numbers/completion.json)

### Does agreement remove the false alarms?

We tested a common shortcut after seeing the marginal results. We retained a binary judgment only if every specified call returned the same definite answer. Full completion meant an explicit full grade or, for native instruction alignment, a 5. Anything lower counted as negative. An invalid or indeterminate response caused abstention. The calls came from the **same model**, so a unanimous decision can repeat one mistake.

| Required agreement | Answered of 800 | Positive coverage | Negative coverage | True positives | False positives | Precision | FPR on answered negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both video prompts | 629 | 74.0% | 80.1% | 135 | 78 | 63.4% | 16.1% |
| Both video prompts and native IA | 579 | 64.3% | 75.0% | 116 | 51 | 69.5% | 11.3% |
| All five calls, including both still-image prompts | 396 | 41.3% | 52.2% | 75 | 29 | 72.1% | 9.2% |

Unanimity yielded 91.7% balanced accuracy among answered clips. It retained only 75 of the 196 genuine completions as positives. Of 29 unanimous false positives, 28 involved the intermediate grade. Even the strictest agreement filter left a false-positive rate above 2%. The 2% value is a reference from the simulator protocol. This public benchmark has different labels and cannot certify an E6 task cell. [Agreement counts and intervals](numbers/concordance.json)

## Can two robot progress models improve the instruction score?

**The original judge did better alone.** We tried replacing only its instruction rating with the equal mean of three expected grades. Instruction correlation fell by 0.087. Mean absolute error increased by 0.140 grades [0.098, 0.181]. Leaving out any one of the eight sources still reduced correlation by 0.080 to 0.091. Substituting either progress model alone made the loss larger.

We used the [two released 8B models](EPISODES.md) on all 800 videos. Each supplied a valid grade and a five-digit distribution on every video. The three-way mean costs two extra model calls per clip and uses no fitted weights. We fixed this check after seeing the native RoboJudge results and before either progress model processed this benchmark. It is an exploratory transfer test. The two extra judges were trained to estimate task progress, which can differ from following every detail of an instruction.

| Ratings | Instruction score | Pearson r | Difference [95%] | MAE | MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instruction | RoboJudge | 0.78412 | Reference | 0.5574 | 0.6558 |
| Instruction | RoboReward | 0.53357 | -0.25055 [-0.30139, -0.20088] | 0.8709 | 1.3200 |
| Instruction | Reward-R1 | 0.47569 | -0.30843 [-0.36684, -0.25185] | 0.9228 | 1.8095 |
| Instruction | Mean | 0.69715 | -0.08697 [-0.11849, -0.05610] | 0.6972 | 0.8360 |
| Both | RoboJudge | 0.72750 | Reference | 0.6097 | 0.7235 |
| Both | RoboReward | 0.58026 | -0.14725 [-0.17723, -0.11851] | 0.7664 | 1.0556 |
| Both | Reward-R1 | 0.53948 | -0.18802 [-0.22276, -0.15336] | 0.7924 | 1.3003 |
| Both | Mean | 0.67837 | -0.04914 [-0.06704, -0.03138] | 0.6796 | 0.8136 |

Instruction uses 800 ratings. Both pools the 800 instruction and 800 physical ratings as in the benchmark. Every row keeps the native physical rating unchanged. MAE and MSE are mean absolute and mean squared errors in grade units and squared grades respectively. The interval compares correlations to RoboJudge’s expected rating on the same examples. We resampled 558 source–task groups within source 10,000 times, with both dimensions of each video kept together. The intervals are descriptive, without adjustment for the extra comparisons. [Source sums, paired errors and omission checks](numbers/grade-transfer.json)

See [the split check](check_judge_splits.py) and [reproduction instructions](LEVELS.md#how-to-repeat-the-analysis) for the independent digest and label comparison. File hashes establish byte identity. They cannot detect a re-encoded copy or tell which files a model actually saw during training.
