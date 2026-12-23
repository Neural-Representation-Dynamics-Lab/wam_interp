# What a learned combination can recover

The [grade lookup](LEVELS.md) is an optimistic limit. It sees the answers. We wanted to know what happens when a small classifier has to predict the results of tasks left out of fitting.

We planned this analysis after seeing the ceiling on execution endings. We used earlier executions throughout and excluded the 200 fresh runs. Some earlier results on external data were already known. JevAny on WorldFailBench is an additional evaluation. No external labels contributed to fitting. The [analysis plan](TRANSFER_PLAN.md) gives the order in which we made these choices.

## Predicting an ending on a different task

We retained four sets of video ratings, RoboJudge, RoboReward, Reward-R1 and JevAny. Per reader we used the expected grade rescaled to 0–1 and an indicator that the most likely grade was 5. RoboJudge used its short history here and the other readers used 33 frames. The classifier never received both the previous and current scores at once. Expected ratings retain distinctions lost by rounding, so the ceilings for integer ratings do not bound these predictors.

We withheld all five policies and both appearances on one of the ten tasks, fit on the other nine, and repeated this until every episode had predictions. The fits minimize weighted logistic loss plus half the squared norm of the slopes. Total weight is the number of training executions. Both fits devote half to successes. The endings fit gives the other half to timeouts. The near-miss fit splits the remaining half equally between timeouts and the negative instant one command before each success. The ordinary cutoff is 0.5. The strict rule requires a higher score than the second highest training timeout. This empirical rule has no error guarantee. JevAny uses grade 5 directly.

“Too early” counts a positive verdict just before actual success. “Exact” requires a negative followed by a positive. Adjacent balanced accuracy compares the two instants separately among the 506 successful episodes. It puts equal weight on the two instants. Each comparison uses the same fixed ten tasks.

| Rule | TP /506 | FP /94 | Ending BA | Too early /506 | Exact /506 | Adjacent BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JevAny | 452 | 15 | 86.69% | 443 | 15 | 50.89% |
| Endings | 450 | 16 | 85.96% | 440 | 15 | 50.99% |
| Endings, strict | 218 | 3 | 69.95% | 217 | 14 | 50.10% |
| Near misses | 421 | 14 | 84.15% | 406 | 20 | 51.48% |
| Near misses, strict | 222 | 3 | 70.34% | 215 | 19 | 50.69% |

**Adding nearly successful negatives helped on five more success pairs.** The gain over JevAny was 0.99 percentage points, with paired 95% intervals of [0.00, 2.04] resampling starts and [0.00, 2.51] resampling whole tasks. This yielded just 20/506 exact pairs. Final balanced accuracy decreased by 2.53 points [−3.66, −1.24] across starts or [−6.73, 0.56] across tasks. Both strict variants made 3 errors on the 94 timeouts (3.19%). Even the best held-task result on adjacent pairs left 486 successful transitions unresolved or incorrect.

## Would the combination work on new videos?

We fit each classifier once on all ten tasks. The World columns use the 1,200 [WorldFailBench](TRANSFER.md) records. The generated columns use 800 [RoboJudge-Bench](BENCHMARKS.md) videos with 196 judged fully successful. Both use their own published outcomes, including their respective definitions of failure. No threshold was reset on either dataset. These are public evaluations using existing labels. The policies' imagined trajectories in our experiment have no such reference.

| Rule | World hits | World FP | World BA | Generated hits | Generated FP | Generated BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JevAny | 610/642 | 116/558 | 87.11% | 149/196 | 185/604 | 72.70% |
| Endings | 627/642 | 118/558 | 88.26% | 153/196 | 185/604 | 73.72% |
| Endings, strict | 540/642 | 44/558 | 88.11% | 85/196 | 61/604 | 66.63% |
| Near misses | 609/642 | 104/558 | 88.11% | 126/196 | 124/604 | 71.88% |
| Near misses, strict | 566/642 | 40/558 | 90.50% | 69/196 | 42/604 | 64.13% |

The strict near-miss fit reached **90.50%** balanced accuracy on WorldFailBench but marked 40/558 failures complete (7.17%). On generated clips it identified only 69/196 successes at 42/604 false positives (6.95%). No combination met the joint accuracy and false-alarm targets. Counting each of 1,103 distinct WorldFailBench videos once gave 528/594 successes detected and 39/509 false alarms for this same rule (90.61% balanced accuracy).

### What did the fourth reader add?

- For the [lookup with access to the correct labels](LEVELS.md) the best balanced accuracy under the coverage and false-positive limits rose from 64.42% with three integer grades to **68.77% with four**. This second bound allows 88 unanswered positives and eight unanswered negatives. It leaves 219 hits on 554 answered positives and 11 false alarms on 550 answered negatives. The four-grade ceiling was 67.38% on unique movies. The high unconstrained scores above permit more false positives.
- On all 1,200 records, taking JevAny's median grade gave 606/642 hits and 80/558 false alarms (90.03% balanced accuracy). Its [5th–95th percentile rule](EPISODES.md) achieved **98.21%** balanced accuracy on the 754 questions it answered. It answered 418/642 positives and 336/558 negatives. Its 12 false positives amount to 3.57% of answered negatives. It missed both the minimum coverage and the maximum false-positive requirements.
- These examples illustrate three ways to get a high number. A model can answer only the easiest cases, accept more false alarms, or distinguish clearly finished episodes from timeouts. Each still needs a separate test near the first successful action.

## Checks

The [aggregate results](numbers/rating-transfer.json) include the 60 physical-start totals, the repeated-movie controls, class-specific decisions and the amount of numerical disagreement between implementations. We grouped all copies of a start across policies and appearances and resampled six starts within each task, then resampled whole tasks separately. We used 10,000 draws for each, with the same draws for every comparison. Intervals describe variation in these test groups, conditional on the fitted models. They omit model fitting uncertainty.

The [NumPy implementation](rating_transfer.py) accepts arrays of grades and expected grades. Its `crossfit` function reproduces the leave-one-task-out fits given those arrays, simulator outcomes and start groups. The [standard-library verifier](verify_rating_transfer.py) checks counts without access to recordings. An independent L-BFGS fit with the same weights and penalty agreed on all tested decisions. Its largest logit difference across 22 fits and 1,200 histories was less than 0.000003. The release omits fitted parameters and individual ratings.

To replay the public WorldFailBench rating comparison, use the [checkpoint versions, environment and licensing notes](EPISODES.md) and the [original archive](TRANSFER.md). Set `TMPDIR` to a directory with space to unpack the clips.

```bash
python -B verify_rating_transfer.py
python -B resample_change.py
python replay_choice.py world --data "$DATA/world/dataset.tar.gz" \
    --base "$DATA/base4" --adapter "$DATA/adapter4" --reasoning "$DATA/r1"
```
