# Separating frame count from image size

The [first comparison](EPISODES.md) gave two surprises. On RoboRewardBench the order of the two 8B models by mean absolute error differed from the published order. On our executions shortening the video and reducing its resolution together changed which endings received top grades. Would varying one property at a time help explain these observations?

This is a diagnostic on known data. We fixed [this comparison](FORMATS_PLAN.md) after seeing those results and before scoring the intermediate settings. The [Reward-R1 paper](https://arxiv.org/html/2612.19314v1) describes the long, high-resolution format for policy rollouts. We could not verify its exact preprocessing on the public benchmark. None of the four settings is presented as a reconstruction of undocumented choices.

## What stayed fixed

Both readers received the same task text and RGB array within each setting. We kept the original checkpoints, model-specific prompts and parsers, generation limits, BF16 precision and greedy decoding. For the benchmark we decoded the video and selected uniformly spaced frames including both endpoints. Counting decoded frames was important. The headers of 502 of the 2,551 distinct source files reported different counts. We used decoded lengths in the initial analysis too. The 2,830 distinct questions cover 2,831 rating rows.

For the 600 execution histories we always started with the same 33-image sequences and selected eight evenly spaced positions from those when required. The last image is either the end or its immediate predecessor. Resizing always starts from the original RGB picture. There is no new camera detail when we enlarge existing pixels. For either media source, the input processor uses 2 fps. It repeats the last frame of an odd-length input to fill a temporal patch. Changing length also changes the nominal duration and how the last image shares a patch with the preceding one.

The table keeps both original comparisons. “Early yes” counts calls at T−1 across all 600 executions. “Exact” requires a negative at T−1 and a positive at T on a successful execution. Final balanced accuracy (BA) gives equal weight to the 506 successes and 94 timeouts. The grade test weights each released rating equally. The next column gives every one of the 23 sources equal weight.

| Model | Frames × side | Grade MAE | Equal sources | Success hits | Timeout TN | Early yes | Exact | Final BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboReward | 8 × 256 | 0.7185 | 0.6351 | 0/506 | 94/94 | 0/600 | 0/506 | 50.00% |
| RoboReward | 8 × 512 | 0.6076 | 0.5411 | 0/506 | 94/94 | 0/600 | 0/506 | 50.00% |
| RoboReward | 33 × 256 | 0.5337 | 0.4041 | 26/506 | 92/94 | 26/600 | 2/506 | 51.51% |
| RoboReward | 33 × 512 | 0.4437 | 0.3558 | 14/506 | 92/94 | 11/600 | 6/506 | 50.32% |
| Reward-R1 | 8 × 256 | 0.7185 | 0.5811 | 2/506 | 94/94 | 4/600 | 1/506 | 50.20% |
| Reward-R1 | 8 × 512 | 0.6249 | 0.5186 | 0/506 | 94/94 | 1/600 | 0/506 | 50.00% |
| Reward-R1 | 33 × 256 | 0.5938 | 0.4729 | 222/506 | 88/94 | 231/600 | 22/506 | 68.75% |
| Reward-R1 | 33 × 512 | 0.5334 | 0.4409 | 227/506 | 86/94 | 230/600 | 27/506 | 68.18% |

![The same four video inputs have different effects on grade error, final classification and exact success timing.](figures/video-settings.png)

## What changed the public grade error?

Both models had lower mean absolute error (MAE) with the larger images at fixed frame count and more frames at fixed image size. **The gap between models depended most clearly on frame count.** At 8 × 256 they tied in total absolute grade error. At 8 × 512 the difference was +0.0173, with the paired interval spanning zero. At 33 × 256 and 33 × 512 RoboReward had lower error by 0.0600 and 0.0897 respectively.

The first four rows are error levels. The next four change one setting at a time, subtracting the smaller input from the larger. The interaction is the effect of doubling the side at 33 frames minus the effect at eight. Positive values in the last column favor RoboReward on levels or indicate an increase in its relative advantage on differences. The paired 95% intervals resample 1,172 connected video families within their 23 data sources 10,000 times, with both models and every format kept together. These are descriptive intervals without a correction for the number of contrasts.

| Grade error | RoboReward | Reward-R1 | R1 minus RoboReward |
| --- | ---: | ---: | ---: |
| 8 × 256 | +0.7185 [+0.6811, +0.7565] | +0.7185 [+0.6786, +0.7596] | +0.0000 [-0.0302, +0.0303] |
| 8 × 512 | +0.6076 [+0.5753, +0.6412] | +0.6249 [+0.5900, +0.6616] | +0.0173 [-0.0128, +0.0472] |
| 33 × 256 | +0.5337 [+0.5009, +0.5681] | +0.5938 [+0.5567, +0.6323] | +0.0600 [+0.0286, +0.0918] |
| 33 × 512 | +0.4437 [+0.4149, +0.4737] | +0.5334 [+0.4995, +0.5695] | +0.0897 [+0.0609, +0.1196] |
| Double side at 8 | -0.1109 [-0.1357, -0.0863] | -0.0936 [-0.1195, -0.0680] | +0.0173 [-0.0141, +0.0485] |
| Double side at 33 | -0.0901 [-0.1136, -0.0668] | -0.0604 [-0.0860, -0.0343] | +0.0297 [-0.0004, +0.0608] |
| More frames at 256 | -0.1847 [-0.2267, -0.1432] | -0.1247 [-0.1657, -0.0838] | +0.0600 [+0.0214, +0.0980] |
| More frames at 512 | -0.1639 [-0.1964, -0.1319] | -0.0915 [-0.1253, -0.0575] | +0.0724 [+0.0409, +0.1054] |
| Interaction | +0.0208 [-0.0091, +0.0508] | +0.0332 [+0.0011, +0.0670] | +0.0124 [-0.0294, +0.0543] |

Adding frames increased the gap by 0.0600 at 256 and 0.0724 at 512. Both paired intervals excluded zero. The two changes in gap from doubling the side had intervals that included zero, as did the interaction. The larger model difference with more frames does not tell us which implementation detail accounts for the earlier disagreement with the published order.

### Which videos count most?

Each number below is Reward-R1 error minus RoboReward error. The first four columns restrict the source population or change its weighting. The counts are numbers of sources where Reward-R1 had lower, tied or higher error. The last column counts the changed grades on the first 120 distinct questions when we repeated the run at batch size 10, in the order RoboReward / Reward-R1.

| Frames × side | Arena | OXE | Equal families | Equal sources | Lower / tied / higher | Changed grades at batch 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 × 256 | +0.0770 | -0.0421 | -0.0441 | -0.0540 | 11 / 0 / 12 | 0 / 6 |
| 8 × 512 | +0.0770 | -0.0153 | -0.0121 | -0.0224 | 12 / 0 / 11 | 2 / 8 |
| 33 × 256 | +0.0190 | +0.0825 | +0.0714 | +0.0688 | 7 / 1 / 15 | 1 / 12 |
| 33 × 512 | +0.0840 | +0.0928 | +0.0806 | +0.0851 | 7 / 0 / 16 | — |

Weighting matters most at eight frames. With equal weight for every source, Reward-R1 had lower error at both eight-frame sizes. With equal weight per rating those comparisons were tied or favored RoboReward. Giving every connected family equal weight also favored Reward-R1 for eight frames. All three weightings favored RoboReward at 33 frames.

**Parsing.** RoboReward returned a grade on all benchmark inputs. Reward-R1 had one unparsed grade at 8 × 256 and 19 at 8 × 512, none at 33 frames. We followed the plan and used the middle grade, 3, for unparsed answers in the error comparison. As a check, replacing that number by any grade in 1–5 can change absolute error by at most two per rating. Across the 2,831 rows the largest possible changes in the two means are therefore 2/2,831 and 38/2,831. The exact tie at the smaller setting depends on this convention. The sign at 8 × 512 is preserved even though the sampling interval spans zero.

**Repeatability.** The earlier 33 × 512 runs used batches of 10, and the 8 × 256 execution runs used 16. We ran the new conditions at 24. Repeating the first 120 public questions per new setting at 10 changed 3/360 grades for RoboReward and 26/360 for Reward-R1. The repeat used identical inputs at a different batch size. We left the original answers in all tables. Small differences should be interpreted with care, especially when comparing the old settings with new ones.

## Does the judge know which command finished the task?

Each question presents one history. We count grade 5 as a report of completion, grades 1–4 as a negative and any unparsed grade as incorrect. Reward-R1 at 8 × 512 had one pair with an unparsed answer. There were no others. The positive endpoint and the previous instant are scored independently. A good judgment of the endpoint can come with an early alarm.

With eight frames both readers almost always answered negatively. At 33 × 512, **Reward-R1 gave the top grade on 227 of 506 successes, but on 200 of those 227 it had already done so one command earlier**. Only 27/506 (5.34%) had the correct negative-to-positive transition. RoboReward identified 6/506 (1.19%). Even on familiar tasks these grades cannot supply precise success labels.

At a fixed 512 pixels, going from eight frames to 33 increased Reward-R1’s final balanced accuracy by 18.18 percentage points [14.89, 21.53], while exact transitions rose by 5.34 points [3.14, 7.69]. With 33 frames fixed, doubling the side changed exact timing by +0.99 points [−1.60, 3.76]. These intervals use 10,000 paired resamples of the 60 physical starts within tasks. Resampling ten whole tasks widened the two frame-count intervals to [9.78, 27.58] and [2.72, 8.00]. All model and setting contrasts for both resampling schemes are in the [numerical record](numbers/video-formats.json).

The public ratings and these command-level decisions answer different questions. A lower grade error on broad demonstrations did not carry over to more precise timing here. The data provide no direct labels for imagined success.

## Repeating the public part

Use the datasets and frozen checkpoints in [these setup instructions](EPISODES.md#repeating-the-public-comparisons). The full CPU check verifies the decoded inputs and prompt digests against the two inference runs. The optional limit runs the code path without producing a benchmark report. The full GPU command repeats every public input setting with both checkpoints in sequence, including the batch checks. Changes in the decoding stack, accelerator or numerical kernels can change a greedy answer. Predictions from the private execution histories are not needed for the public-data comparison.

```bash
export HF_HUB_OFFLINE=1
python -B replay_formats.py --data "$DATA/reward" --check-only
python -B replay_formats.py --data "$DATA/reward" --sft "$DATA/sft" --reasoning "$DATA/r1" --limit 2
python -B replay_formats.py --data "$DATA/reward" --sft "$DATA/sft" --reasoning "$DATA/r1"
```

[Full aggregates and within-source comparisons](numbers/video-formats.json) · [Input sampling](factor_video.py) · [Paired statistics](factor_stats.py) · [CPU verification](verify_factor.py) · [Replay script](replay_formats.py)
