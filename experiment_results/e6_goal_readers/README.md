# E6 · What a robot forecast tells us

Five policies can predict where the hand is going. Can we also use the forecast to tell which part of the instruction the robot will satisfy next? And can the same measurement tell us that an imagined episode reached its goal?

**The forecast helped predict execution. We still cannot certify what the imagined episode accomplished.** These are different claims. If an imagined action differs from the executed one, the simulator can tell us what actually happened. It cannot tell us whether a reader interpreted the imagined video correctly.

This study extends [E6 on the first 40 physical starts](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/pull/52). The main replication uses **60 additional starts** from the ten LIBERO-10 tasks. We repeated each start across five policies with ordinary and altered appearances, giving 600 executions. We pair each forecast with what happened before the next replan. Faster-WAM and Long-WAM provide diagnostic decodes. The other three provide ordinary video forecasts. We then ran **200 more executions on 20 additional starts** to test change and completion readers with fixed rules. Both panels cover the same ten tasks. No human produced new labels for these experiments.

See the [retained and excluded interval breakdown](RESULTS.md#why-the-interval-filter-matters) for the tracking sensitivity analysis. Run `python interval_audit.py` here to check task means and support against the aggregate release. With the original five private motion exports available, `python interval_audit.py /path/to/exports` rebuilds the split on standard output. The public aggregates alone cannot reconstruct the excluded windows.

## Three findings to take to the paper

1. **Forecast images add information beyond issued commands and predicted hand motion.** The earlier change predictor never trained on OpenWAM or LingBot-VA. On these two policies together, adding forecast scores for task requirements raised average precision from 0.262 to 0.666 on 271 changes in 11,592 questions. The paired gain was 0.404 [0.348, 0.459]. Both policies improved separately. This is evidence about prediction. It cannot establish which signals a policy used internally.
2. **How we track the hand changes the conclusion.** A dedicated reader of the forecast had 1.040 pixels of mean error against the simulator projection, versus 1.591 for fitted history. CoTracker's apparent advantage over a separate state lookup was close to zero across all eligible windows and 0.972 pixels after the usual filter. The filter retained 68.5% of windows. The dedicated reader did better than both references without applying the filter.
3. **A higher score is easier than an exact decision.** A locked image reader ranked the first successful frame above its predecessor on 487/506 successes, yet classified both correctly on only 217. Even copying the current state passed 64 of 71 supported cells on regular windows while missing all 382 changes. This is a negative result for using those checks alone to fill E12.

![Adding forecast scores improved prediction for both policies held out of fitting. The hand-tracking gain depends on the measurement.](figures/forecast-gains.png)

The green rows are the two policies held out of fitting. “Combined” pools all five policies. The two hand measurements compare CoTracker and a trained position reader against the same history baseline. [How the comparisons differ](RESULTS.md).

[Results, intervals and policy breakdown](RESULTS.md) · [Design and checkpoint links](METHODS.md) · [Question definitions and pretrained models](READERS.md)

[Decisions recorded before the additional starts and two 8B evaluations](DECISIONS.md)

## What survived on the 20 additional starts?

- **Detecting changes.** In 5,633 windows, only 136 of 10,897 requirements changed. Comparing scores across camera images raised change F1 from 0.385 to 0.664. The same test on reconstructed observations gave 0.384 to 0.674. Both comparisons met the point targets. The reduction in total errors relative to copying the starting state remained uncertain when we resampled tasks. On forecasts scored against execution, [omitting one start](HELD.md) can reverse the direction of that difference.
- **Detecting the instant of completion.** A classifier distinguished successful endings from timeouts with 98.51% balanced accuracy. Replacing timeouts with the instant before each success cut that to 66.67%. Even the stricter four-command rule gave 241 false alarms for 12 true positives at [regular camera checks](ENDINGS.md). Adding the [wrist view](CAMERAS.md) improved correct final pairs from 74 to 78 out of 168 but increased the number of episodes with an earlier alarm by one.

### Could a supervisor with tools recognize success?

[Ora](https://ora-omni.github.io/) uses a vision-language supervisor with simulator access. We borrowed the idea to test recognition only, with two open models and 57,600 total queries including matched repeats. We did not rerun the training method.

On the new 168 successes, the direct RGB rule got both instants right 67 times. With the same scores plus the original pictures, Qwen got 5 right and Molmo got 31. With pictures replaced by gray, they got 56 and 65. A physical rule with [time-matched simulator state](PHYSICS.md) identified all 168, but those measurements are unavailable for an imagined clip. [Full supervisor comparison](SUPERVISION.md) · [When object motion is hard to see](VISIBILITY.md).

## Comparisons with published models

These tests use different targets. On [RoboJudge-Bench](BENCHMARKS.md) reading the rating probabilities from the same inference increased pooled Pearson correlation from 0.71899 to 0.72750 across 1,600 ratings. The [paper](https://arxiv.org/abs/2610.27782) reports 0.719. The difference between our two scores was positive in paired resampling, but mean absolute error increased. That trade-off matters for any system expected to give a correct rating on a particular video.

In [two timing sessions](SPEED.md) on one A100, a specialized reader had **156.57× and 98.44×** the throughput of RoboJudge and **50.21× and 55.94×** that of Qwen at batch size 12. Single-query ratios ranged from 9.41× to 22.44× across both models and sessions. All 12,000 decisions in the repeat matched the first session. Speed and accuracy are separate here. The specialist recognized only 32/88 successful transitions on the timing set.

[Changing how we sampled the video](FORMATS.md) mattered. At 33 frames and 512 pixels per side, RoboReward had lower mean absolute grade error than Reward-R1 on the 2,831 public ratings, 0.4437 versus 0.5334. On our recordings, Reward-R1 got both sides of the success transition right 27/506 times and RoboReward 6/506. Reward-R1 called 227 successful endpoints complete, but 200 of those were already positive on the preceding command.

### Can four grades identify the exact successful action?

On 314 of 506 successful episodes, none of RoboJudge, RoboReward, Reward-R1 or JevAny changed its integer grade at success. Even a single fixed lookup designed with all the test labels could get at most **97/506** transitions right from those four grades alone. We [solved that problem exactly](COLLISIONS.md). The 217/506 image-reader result above uses additional evidence and different training. This limit concerns these outputs and histories. It does not apply to raw images, continuous scores or a judge with memory.

## Where to look

| Question | Analysis |
|---|---|
| What signal remains after controlling for motion, task order and time? | [Forecast prediction, motion and clock matching](PREDICTION.md) |
| Which physical changes are visible when the robot pose stays fixed? | [Restored demonstrations and stress tests](STRESS.md) |
| Does restoring the same dynamic state reproduce the scene? | [Fixture placement, reset seeds and replay code](FIXTURES.md) |
| Are the mistakes concentrated near a true change? | [Timing, censoring and follow-up](TIMING.md) |
| Can changing the cutoff or learning task completion help? | [Adjacent pictures, timing limits and the joint model](ONSET.md) |
| Does comparing images within one scene reduce false alarms? | [Known initial state](CHANGE.md) and [separate physical starts](HELD.md) |
| Can a reader infer success from recent motion or the camera layout? | [Stopping and orientation checks](ENDINGS.md) |
| Does the wrist camera add evidence at contact? | [Single-observation camera check](CAMERAS.md) |
| Can a released model replace the trained requirement reader? | [Matched questions](PRETRAINED.md) and [implementation speed](SPEED.md) |
| Does a video judge's full rating distribution help? | [RoboJudge-Bench](BENCHMARKS.md) and [transfer to other videos](TRANSFER.md) |
| Do two 8B progress models recognize completion? | [Full attempts and RoboRewardBench](EPISODES.md) and [cutoffs and abstention](CUTOFFS.md) |
| Can a better rule recover completion from any combination of the emitted ratings? | [Joint ratings and partial completion](LEVELS.md), [exact timing limit](COLLISIONS.md) and [learned combination](MIXTURE.md) |
| Does changing the number of frames or pixels change the results? | [Matched format comparisons](FORMATS.md) |
| Can a vision-language model tell whether the task is finished if we give it tools? | [Physical and RGB monitors](SUPERVISION.md), [simulator timing](PHYSICS.md) and [visible movement](VISIBILITY.md) |

## Check the numbers locally

From this directory use Python 3.10 or newer. The arithmetic checks use the standard library. Resampling also needs NumPy. Figure regeneration needs Matplotlib 3.7 or newer. No camera files, GPU, network or simulator are needed for these commands.

```bash
python -B check_math.py
python -B verify.py
python -B resample.py
python -B resample_change.py
python -B figures.py --out /tmp/e6-figures
python -B figures.py --format pdf --out /tmp/e6-paper
```

Each analysis links to the unrounded [JSON records](numbers/). The checks reconstruct counts, scores, method selection, paired comparisons and displayed values from aggregate evidence. They cannot independently verify the content of a private image or regenerate a trained checkpoint. Optional commands in the benchmark sections repeat public input and inference checks. The data, weights, episode-level outputs and free-text model responses stay outside this release.

### Earlier controls and audit records

- [Schedule and version commitments](numbers/provenance.json) and [paired error counts by anonymous group](numbers/strata.json).
- [Original baselines and screen exclusions](numbers/earlier.json), [100 prior executions](numbers/retrospective.json) and [change predictions on those starts](numbers/prediction-previous.json). These are checks on known data. The main results never pool them with the replication.
- [Additional distances to a true transition](numbers/timing-diagnostics.json), including cases where the condition never changes. These summaries reuse the same windows.

The intervals condition on the fitted models and the particular tasks. The exploratory analyses were motivated by earlier results and do not replace the specified primary comparisons. None of the public benchmark scores certify the correctness of labels on imagined LIBERO episodes.
