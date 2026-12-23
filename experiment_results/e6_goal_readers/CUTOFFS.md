# Would a better cutoff or a committee solve the problem?

We need a verdict for a whole attempt. A good rank correlation is useful, but we also need the positive and negative calls to mean something at a useful rate. We kept two questions separate.

1. Does a fixed rule perform well without fitting to evaluation data?
2. If we already knew every answer on the test set, could even an optimistic choice of score thresholds meet our requirements?

These are diagnostic tests of complete tasks. The reference targets are at least 80% of each true class answered, at most 2% false positives among answered negatives and balanced accuracy of at least 85% among answered examples. We checked these percentages after pooling a panel. Passing here would still leave the per-condition, per-policy, per-task checks and the transfer to WAM imagination unresolved.

## Calls and denominators

Each of the two [8B reward readers](EPISODES.md) has a 33-frame history. RoboJudge receives its native instruction-alignment video input on the public data and a short history at the ends of the simulator episodes. Each model supplies a grade from 1 to 5 and the conditional mean over those digits when aligned logits are available. Use the emitted grade as the fallback if a score exists but logits do not. Leave a missing grade unanswered.

We call the task complete for a grade of 5. The majority rule needs at least two matching votes. Unanimity needs all three. A separate rule takes the mean of the three expected ratings and calls it complete at 4.5 or above, provided all three are available. We did not tune mixture weights or cutoffs. The study was planned after earlier RoboJudge results and before inference with either 8B checkpoint.

- **Generated.** All 800 RoboJudge-Bench videos. Only the top completion category counts as positive. Partial completion counts as negative.
- **WorldFailBench.** All 1,200 LIBERO observations with released outcomes. Repeated movies share a prediction. We check unique movies separately when their labels permit it.
- **End of episode.** The last camera image and its history for all 600 executions, including 94 timeouts.
- **First success.** T−1 and T on the 506 successes only. These 1,012 individual answers are a timing stress test. Half are positive by design. This set overlaps the end-of-episode panel.

## How we tested every threshold

For each model's expected score and the equal mean, we sorted the finite scores. Equal values stay in a single block. A rule calls the bottom blocks negative and the top blocks positive. It can abstain in the middle. We enumerated every such partition, including the one-cutoff special case. Missing scores always stay unanswered. With *k* distinct finite scores, there are *k + 1* single cutoffs and *(k + 1)(k + 2)/2* partitions including those cutoffs. The comparison of rates uses integer arithmetic so an exact boundary value counts as passing.

There is also a simple bound. Given *N* negatives, no legal rule may call more than floor(*N*/50) of them positive, even with abstention. Take the longest high-scoring suffix within that budget, counting ties together. Let *T* be its number of true positives. At least ceil(0.8 × *P*) of the *P* positives must still receive answers. Hence recall among answered positives can be at most *T* divided by this minimum, capped at one. Even granting perfect specificity, balanced accuracy can be at most half of one plus that recall bound.

These limits apply to each fixed set of scores and this family of decision rules on the observed sample. A feasible rule found using the test labels has no out-of-sample guarantee. We publish counts and upper bounds without choosing or distributing such a cutoff.

[Threshold and voting code](thresholds.py) · [Arithmetic and exhaustive small tests](verify_thresholds.py) · [Aggregate counts](numbers/thresholds.json)

## What the fixed decisions achieved

| Panel and rule | Positive coverage | Negative coverage | False alarms | Balanced accuracy | Meets all three |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generated · Vote | 100.00% | 100.00% | 10.43% | 72.34% | No |
| Generated · Unanimous | 44.39% | 73.84% | 5.83% | 79.84% | No |
| Generated · Mean | 100.00% | 100.00% | 6.95% | 68.46% | No |
| WorldFailBench · Vote | 100.00% | 100.00% | 2.87% | 60.56% | No |
| WorldFailBench · Unanimous | 40.65% | 83.69% | 0.21% | 49.89% | No |
| WorldFailBench · Mean | 100.00% | 100.00% | 2.33% | 59.58% | No |
| Ending · Vote | 100.00% | 100.00% | 2.13% | 50.12% | No |
| Ending · Unanimous | 54.74% | 91.49% | 0.00% | 50.00% | No |
| Ending · Mean | 100.00% | 100.00% | 0.00% | 50.00% | No |
| First success · Vote | 100.00% | 100.00% | 1.58% | 50.40% | No |
| First success · Unanimous | 54.74% | 56.13% | 0.00% | 50.00% | No |
| First success · Mean | 100.00% | 100.00% | 0.00% | 50.00% | No |

No fixed combination met all three criteria. On the generated clips the majority rule found 108 of 196 full completions with 63 false alarms. Requiring unanimity lost more than half of the positive coverage and still exceeded the false-alarm budget. At first success the equal mean never called an image complete. On that panel a false-alarm rate of zero came with zero recall.

## How close could a perfect choice of cutoffs get?

![Attainable balanced accuracy under each coverage and false-alarm constraint](figures/cutoff-limits.png)

Each entry below is the highest balanced accuracy on the answered examples among rules respecting **both** class coverage limits and the false-alarm limit. A rule would need to reach **85%**. The last column counts how many of the four scores permitted even one such rule.

| Panel | RoboReward | Reward-R1 | RoboJudge | Equal mean | Feasible scores /4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generated | 57.32% | 57.31% | 61.30% | 59.97% | 0 |
| WorldFailBench | 60.34% | 51.27% | 63.08% | 61.80% | 0 |
| Ending | 51.65% | 56.85% | 52.34% | 50.69% | 0 |
| First success | 50.70% | 50.36% | 50.14% | 50.62% | 0 |

Across the four panels and four scores, 95,433 of 6,435,805 partitions passed the coverage and false-alarm checks. **None reached the required balanced accuracy.** The highest was 63.08% for RoboJudge on WorldFailBench. Giving each distinct movie one vote reduced the best value on that panel to 62.42%. These counts describe an exhaustive search of possible decisions on the observed scores. They are neither independent trials nor evidence that a different model or a richer combination could never work.

For example, the generated clips have 604 negatives and 196 positives. Allowing at most 12 false positives lets the RoboJudge alignment score find at most 45 positives. At least 157 positives must receive an answer. Even crediting the reader with perfect specificity gives at most (1 + 45/157) / 2 = **64.33%** balanced accuracy. The full enumeration tightens that bound to 61.30%.

The simulator comparison here keeps RoboJudge’s original short history. The later [matched history study](PRETRAINED.md) asks separately whether changing the video or the prompt changes its decisions. We did not reuse these cutoffs to label any imagined future.

[Can a more flexible rule help?](LEVELS.md) asks whether **any** deterministic mapping of the integer ratings, including a fourth model where available, could meet the same targets on these samples. A nonmonotone rating lookup can use combinations that a cutoff cannot. Conversely, a cutoff on a continuous score can use distinctions that a rating has discarded.

The [held-task experiment](MIXTURE.md) fits an actual classifier on nine tasks at a time and tests it on the tenth. It takes both continuous ratings and completion votes as inputs.
