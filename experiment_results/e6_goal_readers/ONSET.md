# Does the score rise at completion?

A robot may approach the desired state for several seconds before a goal first becomes true. A reader might therefore assign a higher score to the correct picture while giving the wrong yes/no answer for one or both pictures. We tested these abilities separately.

The distinction emerged on the earlier 100 episodes. Of 88 observed successes the locked reader strictly preferred the last picture in 85 cases. Only 32 pairs had a negative answer followed by a positive answer. It scored **both pictures too low** on 46 of the correctly ordered pairs and **both too high** on seven. The remaining three pairs were reversed.

We defined two additional diagnostics in response. We also fit a secondary classifier of whole-task completion using controls from the earlier study. Its plan was written during collection of the 600 new episodes, before analyzing their reader outputs. This work is exploratory. All main [measurement criteria](METHODS.md), including the choice of the original reader, stayed fixed.

## Where could a cutoff help?

Each condition has a logit margin relative to its development cutoff. The task score is the minimum of its applicable condition margins. At a common shift of zero a positive score means every requirement is predicted true. The model sees one query and its allowed history at a time. The analyst compares two scores, one from the last command before success and one from the first successful command. An episode with a timeout has two negative labels.

Suppose the two scores are *a* and *b*. For both answers to be correct on a successful episode a common shift *c* must satisfy *a* ≤ *c* < *b*. Every strictly increasing pair contributes an interval of admissible cutoffs. Ties and decreases cannot be fixed by a cutoff. Counting the greatest number of overlapping intervals gives an **optimistic ceiling** on the observed successful pairs. Summing separate maxima by task gives another ceiling. Each ignores false positives on timeouts and allows access to test labels. We never use either test cutoff for a prediction.

On the earlier 88 successful episodes the common ceiling was 45 pairs and the task-specific ceiling was 59. On the 259 earlier development episodes (230 successes), we searched shifts −3 to +3 in increments of 0.125. We required no increase in early positives on the real grid, no increase in premature positives immediately before success, and no increase in timeouts with either endpoint positive. We maximized correct pairs then preferred a smaller absolute shift, then a larger signed shift. This chose **zero** for both the locked reader and the single-image comparator. [The onset data](numbers/onset.json) include the entire development scan.

## Is the score simply rising throughout the approach?

The last nine real front-camera photographs include eight consecutive command transitions. In a successful episode only the final transition completes the task. None do in a timeout. We scored one picture at a time in shuffled order. We never passed an ordinal position or a termination label to a network. Our main comparison for this diagnostic uses **v01**, a single-image reader. We also checked the locked reader with the anchor held constant and all three other positions set to the current photograph. This changes its context, so its scores should stay separate from normal inference.

The anchor is the first retained camera view. In the earlier replay that was command 12 for LingBot-VA after its initial chunk and command 0 for the other four policies. We use this convention across the study. The temporal ablation and v01 ran on CPU in float32. We record the discrepancy from v01 at the two corresponding A100 BF16 endpoints. Small score differences can change order even if both binary predictions stay the same.

We give an increase one point, a tie half a point and a decrease zero. We compare the last transition to the seven prior transitions in the **same** episode. We also ask how often the final increase exceeds each earlier increase and how often it is the largest of all eight. Ties for largest share the credit equally. For a motion comparison, we repeat the ranking using the mean absolute RGB difference of each neighboring pair of 128 × 128 photographs. The [approach results](numbers/approach.json) report successes and timeouts separately.

This is a diagnostic on clips deliberately taken near stopping. With an explicit timestamp an observer could always pick the last picture on successful episodes. This test cannot measure the reliability of a controller deciding when to stop an untrimmed episode. The [full timeline analysis](TIMING.md) examines earlier opportunities to trigger false alarms.

## Can a second model improve the yes/no decision?

The main image reader estimates each condition separately and applies a conjunction. A second possibility is to estimate a task-level score directly from evidence about those conditions and recent changes. This is a different prediction target. It cannot supply new per-condition validation or repair a failure of a reader screen.

### Data available to the classifier

We used exactly the existing 259 development episodes, excluding the 120 pilot cases. There were 6,845 complete grid windows in each of two streams, real and reconstructed, and two additional real-image queries for each episode. These give 14,208 training queries. Repeated measurements and coincident terminal images are dependent. Labels are the conjunction of the benchmark requirements at the actual time. No forecast is given a label. Every input feature comes from the image histories already available to the main reader.

The model receives no clock, task index, policy or suite identifier, termination marker, simulator state or episode metadata. Choosing a relevant score head still requires knowing the question. For the task with one condition we duplicate that condition instead of introducing an unrelated second condition. We sort the two requirements by their current margins, weaker first. For the single-image feature sets we sort by mean single-image margin. During training and prediction each query is independent of later photographs.

| Input family | Measurements |
|---|---|
| Scalar | The locked reader’s smaller condition margin |
| Picture | v01, v23 and v24 margins on the endpoint. Include the mean and population standard deviation per condition |
| Ensemble | Locked and all 25 individual image-reader margins, aligned by condition |
| Changes | Three single-image margins now and four commands earlier, their signed and absolute differences, means at each time, mean change and standard deviations at each time |
| Movement | Mean RGB absolute difference, maximum and standard deviation of mean change in 16 × 16 pixel blocks, and fractions of pixels with mean absolute difference above 0.02 and 0.10 on a unit scale. Apply log(1 + 100 × feature) |
| Motion and scores | Changes and movement together |
| Joint | Ensemble, changes and movement together |

The three single-image time comparisons use CPU float32. The stored ensemble scores use A100 BF16 inference. We audit agreement at the endpoints where the two paths overlap. No threshold was fitted on the 600-episode evaluation data. Exact byte collisions between the two time positions and any development image are counted. An additional sensitivity check excludes affected episodes if present.

### Fitting and evaluation

We used scikit-learn 1.6.1. For every feature set we held out each entire task in turn and obtained predictions for the held-out development task. The underlying image networks and their calibration already used earlier data, including the development set for selection. These folds therefore only guide the second-stage classifier. They do not estimate generalization of the full procedure.

Each family had two standardized logistic regressions with L2 penalties (C = 0.2 and 2, LBFGS, tolerance 10⁻⁷, at most 1,200 iterations), two histogram gradient boosting classifiers (depth 2 and 4, 90 iterations, learning rate 0.09, minimum leaf size 18, L2 penalty 2, 127 bins, no early stopping), and the equal probability average of all four. The random seed was 171218. We kept all 35 attempts.

For each out-of-fold probability series we tested 500 cutoffs from 0.002 to 1 in steps of 0.002. A score must exceed the cutoff to count as positive. An episode incurs one penalty for each of the following.

- The last two answers include a mistake. The required pattern is no then yes on success and no then no on timeout.
- At least one real grid answer fires before completion.
- At least one reconstructed grid answer fires before completion.

A timeout has no successful moment, so every grid trigger in that episode counts as early. The lowest total penalty wins. Ties favor fewer grid alarms across both streams, more correct pairs on successes, then the larger cutoff within a method or the lexicographically first method between methods. We refit the chosen method and the strongest scalar-only comparison on all development queries and kept their cutoffs fixed. The private fit files are identified by digests. The offline check recomputes the choice from the released development counts.

The improvement rule requires at least five percentage points more correct adjacent pairs on successes than the locked reader, a positive lower end of the paired 95% interval, no increase in timeouts with either endpoint positive and no increase in episodes with early alarms on either grid. We resample six starts within each of ten tasks 10,000 times as in the primary comparison. These checks only describe the observed task panel. A pass would still require independent replication and a wider test before using the classifier on generated episodes.


### What the development set decided

The locked reader had the lowest penalty. We retained it as the primary measurement and froze the best of the 35 alternatives for a paired secondary comparison. Neither the development totals nor the post hoc costs are the test results.

| Development rule | Correct last pair on 230 successes | Early camera alarms | Early codec alarms | Timeouts with a positive | Total penalty |
|---|---:|---:|---:|---:|---:|
| Locked minimum margin | 109 | 3 | 3 | 0 | **127** |
| Joint features, four-model mean, cutoff 0.418 | 114 | 8 | 4 | 0 | 128 |
| Minimum margin recalibrated by logistic regression, C = 0.2, cutoff 0.390 | 105 | 3 | 4 | 0 | 132 |

Early alarms count affected episodes, with all 259 eligible. All 29 timed-out episodes had both final answers correct under each of these three rules. These scores illustrate the tradeoff in using detection of the exact last pair alone. The joint rule recognized five additional successes and fired early on six more episode-stream combinations. The SHA-256 of the local model choice record is `819cd308c0f64a6d4457f6bd75944eb7ba8d8adb739b3da16c59a9626378066e`.
