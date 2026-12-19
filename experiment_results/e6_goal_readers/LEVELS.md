# Could a better rule rescue the final grades?

We asked how much information survives if the evaluator only sees the **emitted integer ratings**. This is stronger than checking thresholds on a chosen mean. The rule can reward disagreement, treat a 3 differently from a 2 in either direction, or give one model the deciding vote for some combinations and a different model for others.

This exploratory follow-up uses the same [three-reader inputs](CUTOFFS.md), including the short RoboJudge histories on the executions. On three of those panels it also uses [JevAny](EPISODES.md). The first three readers are RoboJudge, RoboReward and Reward-R1. We had seen their earlier results when we wrote the plan. The five-option study was running. We kept the 200 new executions out of this analysis.

## The best rule with the answers in hand

Imagine sorting the items by their tuple of grades and looking at the true labels inside each pile. If 30 clips with the same four grades contain 20 complete and 10 incomplete attempts, even a rule that knows all 30 labels must treat them alike. It may call all 30 complete, all 30 incomplete, or leave them all unanswered. A missing grade has its own symbol. We search every attainable combination of counts, allowing a different rule in each panel. We require at least 80% of each true class answered and at most 2% false positives among answered negatives. We ask whether the best possible balanced accuracy on answered cases reaches 85%.

For each tuple, let *p* and *n* be its positive and negative counts. A pure tuple can always be answered correctly. For the mixed tuples we keep a table indexed by false positives and withheld counts in each class. At a fixed index we need only the largest number of true positives. A negative call leaves this state unchanged. Abstaining adds *p* and *n* to the two withheld counts. A positive call adds *p* to the number correct among positives and *n* to false positives. A violation of any coverage or false-alarm budget cannot be repaired by later decisions because the initial denominator includes every row. Drop such states. After processing every tuple, maximize half the sum of sensitivity and specificity over the remaining states. The [calculation](grade_limit.py) compares exact rational numbers. The [checks](verify_limits.py) compare it against direct enumeration on small examples.

The entries below are **ceilings using the test labels**, never performance estimates. The conflicts column reports mixed tuples over distinct tuples for the richest column available. “Paired success frames” treats each of the 1,012 frames as a binary question. It differs from the stricter fraction of 506 pairs for which both answers were correct. These are overlapping samples.

| Panel | RoboJudge | RoboReward | Reward-R1 | JevAny | Three | Four | Conflicts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All generated | 50.00% | 50.00% | 50.00% | 50.00% | 60.20% | 66.24% | 47/185 |
| Complete vs intermediate | 50.00% | 50.00% | 50.00% | 50.00% | 59.19% | 65.26% | 41/150 |
| Complete vs lowest | 88.31% | 67.23% | 50.00% | 50.00% | 94.90% | 98.96% | 22/133 |
| Intermediate, realistic contact | 50.00% | 50.00% | 50.00% | 50.00% | 64.69% | 71.74% | 18/101 |
| WorldFailBench | 50.00% | 53.36% | 50.00% | — | 64.42% | — | 19/40 |
| WorldFailBench, unique | 50.00% | 53.28% | 50.00% | — | 63.96% | — | 19/40 |
| Execution endings | 50.85% | 50.00% | 50.00% | 50.00% | 70.51% | 91.62% | 16/62 |
| Paired success frames | 50.30% | 50.49% | 50.10% | 50.00% | 51.16% | 52.12% | 34/49 |

A single-digit system can get stuck at 50% even if its unthresholded scores rank attempts well. For example, the generated panel permits at most 12 false positives if every negative gets an answer. The highest RoboJudge grade alone would produce 75. Answering fewer negatives makes the false-alarm budget even smaller.

The distinction between a timeout and a near miss matters here. With all four grades the oracle could meet the stated targets on execution endings, with 342 true positives among 405 answered successes and one false positive among 83 answered timeouts. Its maximum was **91.62%**. Replacing the negatives with the instant before success reduced the ceiling to **52.12%** on the balanced adjacent-frame panel. There 991 of the 1,012 questions fell in tuples containing both classes. For [the stricter requirement that both answers be correct](COLLISIONS.md), only 97 of 506 pairs could satisfy one fixed rule.

The comparison above keeps the original three models on WorldFailBench. See the [additional WorldFailBench transfer](MIXTURE.md) for the later fourth reader and the test of an actual learned rule.

## What changes when the object is right and the task is only partly done?

![AUC fell for each judge. Grade-based false positives rose by 11.2 to 28.9 points for individual readers.](figures/partial-completion.png)

The [RoboJudge-Bench rubric](https://arxiv.org/html/2610.27782v1) separates the acting agent, the target object and task completion. We retained the 757 generated clips that received the maximum agent and object marks. We compared the same 196 full completions to 318 intermediate outcomes and separately to 243 outcomes in the lowest category. A more restrictive subset also required the top interaction-realism mark. It contains 88 full and 137 intermediate cases. This selection uses reference labels for diagnosis. It is unavailable to a deployed reader.

For binary calls use grade 5, or at least 4.5 for the equal mean of the four conditional expected ratings. For ranking use each expected rating and their mean, with half credit for ties. The readers use different rubrics, so the mean is only a fixed comparison. The [code](near_goal.py) checks that these runs have complete, finite grades and aligned scores.

AUC gives the probability that the higher-rated outcome outranks a randomly selected lower one, counting ties as half. The last column gives each of the 44 source–task groups containing both full and intermediate examples equal weight. There are 55 comparisons in those groups. A common task directory need not imply the same scene, initial frame or generator.

| Reader | Complete called | Intermediate called | Lowest called | AUC vs intermediate | AUC vs lowest | Matched AUC vs intermediate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboJudge | 130/196 | 69/318 | 4/243 | 0.7864 | 0.9365 | 0.8011 |
| RoboReward | 68/196 | 41/318 | 4/243 | 0.6796 | 0.8346 | 0.7443 |
| Reward-R1 | 133/196 | 109/318 | 41/243 | 0.7283 | 0.8671 | 0.7841 |
| JevAny | 149/196 | 139/318 | 36/243 | 0.7040 | 0.8808 | 0.7898 |
| Equal mean | 78/196 | 35/318 | 3/243 | 0.7677 | 0.9302 | 0.8011 |

On the same 196 complete outcomes, changing the negative examples from the lowest to the intermediate level lowered AUC for every reader. The drops ranged from 0.139 for Reward-R1 to 0.177 for JevAny. On RoboJudge the difference was −0.150 [−0.182, −0.119]. A grade-5 call misclassified 4/243 of the lowest category and 69/318 of the intermediate category. That is an increase of **20.05 percentage points** [15.06, 25.14] in the false-positive rate. Even the four-grade oracle fell from 98.96% to 65.26% balanced accuracy under the same coverage and false-positive constraints.

Averaging the four expected ratings did not clearly improve on the RoboJudge ranking for the intermediate comparison. The AUC difference was −0.0186 [−0.0515, +0.0128]. Requiring top marks for physical interaction as well gave 0.7712 for RoboJudge, with only 11 eligible matched groups. Removing the one known training-file match left the primary intermediate comparison unchanged because that clip was already outside this subset.

These are exploratory comparisons on generated videos from other systems. An intermediate rating need not mean the robot was one command from finishing. We made 10,000 paired draws of the source–task groups within each source, seed 19122026, and report 95% percentile intervals conditional on the readers. Generator, task difficulty, and starting scene can differ between the two negative sets. The results describe where the errors occur. They do not establish that perceived partial progress caused an error.

## How to repeat the analysis

The [aggregate record](numbers/grade-limits.json) contains the cell multiplicities, attainable numbers of answers and errors, matched-pair totals, and paired intervals. Running `python -B verify_limits.py` requires only Python. No labels, private identifiers or scores for individual videos are in this record. The [diagnostic plan](LEVELS_PLAN.md) records when we chose each analysis.

The [optional replay](replay_levels.py) queries all four readers on the public generated-video panel in sequence. It does not access private robot episodes. First follow the [RoboJudge](BENCHMARKS.md#replay-on-public-data), [8B model](EPISODES.md#repeating-the-public-comparisons) and [JevAny](EPISODES.md#replay-the-five-option-comparison) setup, including the adapter's noncommercial terms. Keep the linked model directories, local prompt source and PYTHONPATH. The replay needs the canonical train and test metadata to verify the splits. It needs no training movies. The first online check below retrieves only public file metadata and caches the resulting hash index outside the checkout. Later runs can stay offline.

```bash
export HF_HUB_OFFLINE=0
python - <<'PY'
from huggingface_hub import snapshot_download
from check_judge_splits import REPO, REV, SOURCES
from pathlib import Path
import os

snapshot_download(REPO, revision=REV, repo_type="dataset",
                  local_dir=Path(os.environ["DATA"])/"judge-splits",
                  allow_patterns=["robojudge_release/"+k for k, _ in SOURCES.values()])
PY
split=(--data "$DATA/generated" --metadata "$DATA/judge-splits/robojudge_release"
       --index "$DATA/training-bytes.json")
python -B check_judge_splits.py "${split[@]}" --fetch-hashes --check-colocation
export HF_HUB_OFFLINE=1
args=("${split[@]}" --inference "$ROBOJUDGE_INFERENCE_PY" --judge "$ROBOJUDGE_MODEL"
      --sft "$DATA/sft" --reasoning "$DATA/r1" --base "$DATA/base4" --adapter "$DATA/adapter4")
python -B replay_levels.py "${args[@]}" --check-only
python -B replay_levels.py "${args[@]}" --limit 8
python -B replay_levels.py "${args[@]}"
```

We tested the public split checks on all 800 movies and replayed the numerical assembly from saved model outputs. The combined command is provided for rerunning the four underlying model evaluations. We did not run all four a second time from this wrapper. Different inference kernels can alter a generated digit.
