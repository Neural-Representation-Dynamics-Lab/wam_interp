# What the integer grades leave out

On **314 of 506 successes**, all four judges gave exactly the same four integer grades one command before success as at the instant of success. There is no way for a fixed function of those grades alone to say “no” on the earlier clip and “yes” on the later one. One judge changed its grade on 167 pairs and two changed on 25. No pair had three or four changes. Even when the grades differed, some patterns would need opposite verdicts on different attempts.

![Counts of changing judges and best possible numbers of correctly timed transitions](figures/grade-collisions.png)

## The most favorable possible lookup

We pooled the successful attempts from the 600-execution panel. Keep the [same four readers and clip histories](LEVELS.md). At each instant the input to a downstream rule is a single symbol consisting of one integer grade per reader. The **same function** must judge both clips independently. It receives no clock, pair position, neighboring score, answer text, raw pixels, internal activations or continuous probabilities. It can inspect every reference label while choosing its mapping. It gets credit only if it answers both questions correctly. Abstaining cannot improve that count.

With four readers, 49 symbols actually occurred. Of the 192 pairs on which something changed, at most **97** can be called correctly by one consistent mapping. That is 19.2% of all 506 changes. The [locked reader](METHODS.md) classified both frames correctly on 217 of 506 (42.9%), including 118 of the 314 pairs for which no rating changed and 99 of the 192 remaining pairs. It used simulator supervision, read images directly and saw different histories. This comparison isolates a limitation of this rating interface. It cannot establish a universal ordering of model architectures.

| Available grades | Distinct symbols | Identical pairs | Different pairs | Best exact count |
| --- | ---: | ---: | ---: | ---: |
| RoboJudge | 4 | 416 | 90 | 49/506 |
| RoboReward | 4 | 473 | 33 | 18/506 |
| Reward-R1 | 5 | 433 | 73 | 28/506 |
| JevAny | 4 | 485 | 21 | 15/506 |
| First three | 30 | 329 | 177 | 91/506 |
| All four | 49 | 314 | 192 | 97/506 |

This endpoint differs from [balanced accuracy on individual questions](LEVELS.md). Here the lookup has no separate false-alarm constraint. It may sacrifice every timeout, and we do not use the timeout labels. The choice of which execution pair to query already uses simulator truth. The result does not estimate the accuracy of an online stopping policy.

For the 217-count comparison the image reader had its usual rolling context. When the same trained reader instead received an identical prefix twice with only the final picture changed, it got [210 of these pairs](HELD.md) right. The single-image control got 193. The rating and image methods operate on different inputs, so these counts alone do not identify the source of the gap.

## Would knowing the task help?

We let the lookup use extra context by optimizing a separate answer table for each group. Giving each of the two appearances its own mapping raised the maximum to 103. Using a separate mapping for each of five policies gave 114. Optimizing ten task-specific mappings gave 123 in total. Splitting by both task and policy yielded 151. Further splitting by ordinary versus altered appearance yielded 165 on the 99 occupied combinations. These are all test-set ceilings.

For the separate policy mappings, the earlier image reader exceeded the ceiling on each of the five policies. The separate task comparisons were less uniform. It won five, tied one and lost four. It got **zero** exact transitions on tasks 4 and 5 (49 and 52 successes). On task 9 it got all 46. These groups warrant separate reporting.

| Policy | Successful episodes | Best policy-specific lookup | Locked image reader |
| --- | ---: | ---: | ---: |
| FastWAM IDM | 102 | 20 | 48 |
| Faster-WAM | 93 | 21 | 44 |
| LingBot-VA | 98 | 23 | 36 |
| Long-WAM IDM | 104 | 24 | 37 |
| OpenWAM | 109 | 26 | 52 |

## How we solved it

An entry in row *i*, column *j* of the [aggregate transition matrix](numbers/rating-collisions.json) counts how often symbol *i* immediately precedes success with symbol *j*. A decision assigns 0 or 1 to each symbol. A pair contributes exactly when its row gets 0 and its column gets 1. Maximizing the sum of those entries is a maximum directed cut. A diagonal entry can never contribute, and two opposite directions cannot both contribute.

The [exact solver](lookup_limit.py) eliminates one symbol at a time. For every assignment of its remaining neighbors, it keeps the larger sum over the symbol's two decisions. The largest intermediate table for the four-reader data involved only five remaining neighbors. We checked all six optima with a separate mixed-integer program using SciPy and HiGHS. It has a binary variable for each symbol and each observed off-diagonal cell. For a cell to score, the source must be negative and destination positive. We also recomputed the subgroup optima both ways. The [offline verifier](verify_collisions.py) solves the six pooled problems from their contingency tables and compares small examples to exhaustive search. It checks the subgroup totals. Finer subgroup tables and per-clip outputs stay private.

## How much does the sample matter?

This diagnostic followed inspection of the four-reader results. In 10,000 paired resamples of physical starts within task, the difference between 217/506 and the simpler distinguishability bound 192/506 was +4.94 percentage points, with a 95% percentile interval of [−0.80, +10.64]. The corresponding whole-task interval was [−13.27, +22.93]. Hence the count of identical pairs alone is an uncertain basis for a generalization claim.

We also recomputed the optimal **single** lookup on each resampled panel, including all repeated appearances together. The observed gap was 120/506, or +23.72 points. Its middle 95% spanned [+16.95, +27.11] over starts and [+2.29, +40.88] over tasks. We used seed 19122026 and kept the reader weights fixed. These are descriptive stability checks on a data-dependent optimum, with only ten tasks. They do not establish a population bound. The measurements say nothing directly about successful completion inside a generated LIBERO forecast.
