# LingBot-VA CORR2 handoff results

For the held-out labeler checks, three-seed LingBot results and five-model motion pilot, see [E6 validation](VALIDATION.md). Automated goal labels remain withheld.

Completed on 11–12 December 2026, Malaysia time, using an NVIDIA A100 PCIe with 40 GB VRAM.

We executed [Praneeth's CORR2 handoff](../../docs/corr2_handoff.md) to measure how closely LingBot-VA's imagined gripper motion corresponds to the motion the robot executes. All 69 assigned episodes were captured and measured. The saved data include the final imagined and executed frames needed for subsequent goal labeling.

**The tracking filter matters.** The OOD forecast beat the nearest-state baseline by 2.25 px on the 602 qualifying intervals. Across all 1,227 intervals the estimated advantage fell to 0.46 px with a 95% interval including zero. See the [ID–OOD comparison, filter sensitivity and goal-labeler audit](#follow-up-on-the-69-saved-episodes).

## Study and results

The LIBERO-Plus run used the 49 variants selected in the handoff, with initial state 0 and seed 42. These variants were selected using earlier FastWAM outcomes. The success rate describes this selected sample. Ordinary LIBERO-10 used tasks 0–9 with initial states 7 and 8 and seed 42, giving 20 episodes. These samples have different selection rules, so the success counts below serve as descriptive outcomes.

| Sample | Episodes captured and measured | Task successes |
| --- | --- | --- |
| Selected LIBERO-Plus variants | 49 | 35/49 |
| Ordinary LIBERO-10 | 20 | 20/20 |

The primary LIBERO-Plus analysis compared imagined gripper trajectories with a nearest-state lookup baseline. Forecasts were compared with execution within each replanning interval. Errors are measured in pixels at image resolution 128.

| Primary quantity | Estimate |
| --- | --- |
| Imagined trajectory error | 1.9013 px |
| Nearest-state lookup error | 4.1504 px |
| Lookup error minus imagined error | 2.2491 px |
| 95% cluster bootstrap interval for the difference | [1.8122, 2.6877] px |
| Eligible replanning intervals | 602/1,227 |
| Variants contributing eligible intervals | 49/49 |

The bootstrap resampled variants within base tasks, using 10,000 replicates. The positive interval meets the preregistered criterion that the imagined trajectory predicts execution more accurately than the lookup baseline. A sensitivity analysis using the motion-history baseline also yielded a positive difference of 1.2100 px, with a 95% interval of [0.8066, 1.6075] px. The results support correspondence between forecast motion and execution within a plan interval. Establishing a causal effect on task success requires intervention evidence.

| LIBERO-Plus perturbation | Task successes |
| --- | --- |
| Background textures | 10/10 |
| Camera viewpoints | 5/10 |
| Language instructions | 2/2 |
| Light conditions | 8/10 |
| Object layouts | 3/4 |
| Robot initial states | 6/8 |
| Sensor noise | 1/5 |

## Validation and provenance

The initial episode passed the handoff's simulator replay, visible-gripper projection, benchmark identity, and final-frame checks. Automated tracking and alignment gates passed for both samples, including all seven LIBERO-Plus perturbation groups. The primary estimate is conditional on the predefined interval-quality filter, which retained 602 intervals.

Capture and GPU measurement used commit `e273af7319a716a5e1b9d63c3a8f8fd0b625ce46`. The checkpoint was `robbyant/lingbot-va-posttrain-libero-long` at revision `0e89d1e753019988aba484e8da2dc0810e264d9f`.

The OOD CPU report initially failed when it requested a goal question absent from one perturbation group. Commit `2a58eb792b4b2b6d45f7a90c6cb102d0f3eef137` fixes the question selection to require a question to be present and passing both suite and group gates. That report was regenerated from the saved measurements. The original failure, recovery log, and passing regression tests are included in the full handoff archive. The confirmatory and sensitivity readers ran at the frozen capture revision.

## Numerical files and remaining work

- [handoff-results.json](handoff-results.json) records sample sizes, success counts, descriptive results by perturbation, and the first-episode checks.
- [ood_conf.json](ood_conf.json) contains the frozen primary analysis and its intervals.
- [ood_sens.json](ood_sens.json) contains the sensitivity analyses.
Dun Li retains the complete `LingBot-CORR2-handoff.zip` for transfer to Praneeth's team. It contains all 14 capture and analysis archives, including per-episode data, simulator checks, full reports, labeling pages, provenance, and checksums.

The comparison below uses the ID episodes from this handoff. Praneeth's team can compare it with their independent ID cohort. Manual goal labeling is pending.

## Follow-up on the 69 saved episodes

**The filtered OOD forecasts had a larger advantage over lookup, even though their absolute error was higher.** On the eight shared tasks, the lookup baseline deteriorated by 2.83 px OOD while forecast error rose by 0.45 px. This distinction matters when asking whether the robot follows its imagined motion more closely in unfamiliar scenes. The estimates also depend on tracking quality.

### Comparing ordinary LIBERO (ID) with selected LIBERO-Plus variants (OOD)

The [existing comparison reader](../../scripts/corr2_confirm/ood.py) gives each episode one lookup partner from the next same-task cluster in cyclic order, within the same suite. With the 2 px filter and each suite's original task mix, lookup error minus imagined error was 2.85 px OOD and 1.31 px ID. The OOD minus ID difference was **+1.54 px [0.90, 2.19]**. This descriptive comparison uses the 20 new ID starts collected for goal labeling. The original OOD primary result of 2.25 px used all other same-task variants as lookup candidates.

For an exploratory comparison, we kept tasks 0, 1, 2, 3, 4, 6, 8 and 9, averaged episodes within task, and gave each task equal weight. That leaves 49 OOD and 16 ID episodes. Both suites use the same one-partner rule. Initial states differ between suites. The samples cover one model, one seed and a subset of variants selected using FastWAM outcomes.

| Mean error or difference in px | ID | OOD | OOD minus ID, 95% interval |
| --- | ---: | ---: | ---: |
| Imagined path, 2 px filter | 1.48 | 1.93 | +0.45 [0.16, 0.75] |
| Partner lookup, 2 px filter | 2.63 | 5.46 | +2.83 [2.24, 3.43] |
| Lookup minus imagined, 2 px filter | 1.15 | 3.53 | +2.38 [1.71, 3.07] |
| Imagined path, all intervals | 3.80 | 3.53 | −0.27 [−0.56, 0.01] |
| Partner lookup, all intervals | 2.69 | 5.23 | +2.54 [1.97, 3.11] |
| Lookup minus imagined, all intervals | −1.11 | 1.70 | +2.81 [2.14, 3.51] |

The filtered forecast error was higher OOD on seven of eight tasks. Across all intervals, the estimated absolute difference changes sign and its interval includes zero. The direction of the absolute difference is therefore sensitive to the filter.

### Sensitivity to interval quality

At each latent-frame endpoint within a replan, the quality check measures the distance between the tracked real gripper and the projected simulator position. An interval passes if every endpoint is within the threshold. As in the original analysis, we skip the first interval, average within each episode and then across episodes. Here the lookup searches all other same-task clusters in each suite. Positive differences favor the imagined trajectory. Thresholds other than 2 px and the excluded subset are exploratory.

| Maximum tracking error | OOD intervals | OOD lookup minus imagined, px | ID intervals | ID lookup minus imagined, px |
| --- | ---: | ---: | ---: | ---: |
| 1 px | 353 | 2.65 [2.15, 3.14] | 56 | 1.84 [1.28, 2.40] |
| **2 px** | **602** | **2.25 [1.81, 2.69]** | **119** | **1.31 [1.00, 1.62]** |
| 3 px | 770 | 2.09 [1.72, 2.47] | 154 | 1.31 [0.99, 1.63] |
| 4 px | 872 | 2.04 [1.65, 2.45] | 176 | 1.19 [0.87, 1.50] |
| All | 1,227 | 0.46 [−0.02, 0.96] | 272 | −0.97 [−1.25, −0.70] |
| Excluded at 2 px | 625 | −0.96 [−1.66, −0.23] | 153 | −2.72 [−3.15, −2.30] |

One OOD episode has no qualifying interval at 1 px. All other rows include every episode of each suite. The 2 px result covers 49.1% of OOD and 43.8% of ID intervals. The advantage reverses on the excluded subset. Poor visibility or tracking could affect both the filter and the measured forecast. These data alone cannot distinguish measurement error from a change in policy behavior.

### Tracking versus simulator position

We held the imagined gripper track, endpoints and interval selection fixed. We scored that path first against the tracked real gripper and then against the projected simulator gripper. The gap is the paired difference in forecast errors. It differs from the direct distance between the two references.

| Sample | Tracked reference, px | Simulator reference, px | Simulator minus tracked, px |
| --- | ---: | ---: | ---: |
| OOD, 2 px filter | 1.74 | 1.90 | 0.16 [0.12, 0.21] |
| OOD, all | 2.06 | 3.65 | 1.59 [1.38, 1.81] |
| OOD, excluded | 2.36 | 4.92 | 2.56 [2.15, 3.02] |
| ID, 2 px filter | 1.36 | 1.48 | 0.12 [0.03, 0.21] |
| ID, all | 1.75 | 3.84 | 2.08 [1.79, 2.37] |
| ID, excluded | 2.06 | 5.55 | 3.50 [2.97, 4.04] |

The largest discrepancies occur where the real tracker and simulator already disagree. On excluded OOD intervals those references are 5.43 px apart on average, compared with 0.66 px on retained intervals. The same tracker processes imagined and real frames, so shared tracking errors can reduce the measured distance between them.

All intervals in brackets are percentile 95% bootstrap intervals with 10,000 draws. We resampled variant or initial-state clusters within each task, independently across suites, holding the lookup partners and task set fixed. The intervals describe sampling variation conditional on these choices. Each ID task has only two starts. [Trajectory estimates, coverage and task breakdown](trajectory_followup.json)

### Goal-labeler audit and E12 readiness

**No episode has validated labels for its entire goal.** The earlier 1/25 OOD and 0/27 ID counts combine goal and holding questions. We recomputed the existing checks against simulator predicates on executed frames and their video-autoencoder reconstructions. Both sources require balanced accuracy of at least 85%. With at least 50 negatives, the false-positive rate must also be at most 2%. Fewer negatives leave that check unresolved.

| Suite | Goal questions passing | Holding questions passing | Single-class goal questions | Episodes with any validated goal question after group checks |
| --- | ---: | ---: | ---: | ---: |
| OOD | 1/16 | 0/9 | 5 | 2/49 |
| ID | 0/17 | 0/10 | 10 | 0/20 |

Only the white-mug-on-plate question passed at suite level. Ten OOD and seven ID goal questions fell below the balanced accuracy requirement on at least one source. Three OOD goal questions also exceeded the false-positive limit. The other major issue is timing. The labeler scored complete chunks. **33 of 35 OOD successes and all 20 ID successes ended after the last scored endpoint.** Capture saved these terminal frames separately. Including their simulator labels would give both classes to four additional OOD and nine additional ID goal questions on real frames. That is a coverage calculation. Accuracy on those frames still needs measurement.

E12 needs independent full-goal judgments. The sample contains 14 OOD failures, below the current 60 eligible failures required for inferential bucket results. [Original per-question validation and coverage](labeler_audit.json)

### Terminal validation on the A100, 12 December 2026

**The frozen Qwen2.5-VL-7B labeler missed 48 of 55 successes on actual final images.** An episode counts as a predicted success only when every goal question receives its positive answer. We used the original model revision, prompt, image orientation, resize and strict positive-margin rule. We compared predictions with the conjunction of the simulator predicates at the last executed step. These are labeler errors on real images. They cannot tell us whether an imagined video depicted a correct outcome.

| Real terminal frames | Successes recognized | Successes missed | Failures recognized | False positives |
| --- | ---: | ---: | ---: | ---: |
| LIBERO-Plus | 5/35 | 30 | 14/14 | 0 |
| LIBERO-10 | 2/20 | 18 | No failures sampled | — |

OOD full-goal balanced accuracy was 57.1%. Fourteen negatives give too little evidence for the 2% false-positive check. ID balanced accuracy is undefined because every episode succeeded. These diagnostics reuse the handoff sample and need replication on held-out starts.

We also added only the 53 previously omitted real endpoints to their suites' real-frame question checks. Qwen identified 6/53 complete goals there. Single-class questions fell from five to one OOD and ten to one ID. Only the white-mug-on-plate question passed both the augmented real test and the existing OOD reconstruction test. No ID question passed both. The 53 partial intervals have no saved terminal reconstruction, so the reconstruction test uses the original complete chunks. **Zero episodes have validated coverage for every goal question, even before the OOD group checks.** Automated goal correspondence and E12 bucket estimates remain withheld.

For the 16 endpoints already scored, 31 of 32 question labels matched. On variant 782 the bottom-drawer margin changed from +0.125 to a tie when terminal images were batched by question. Replaying all 49 original frames of that episode in the original order reproduced all 49 drawer decisions. The other goal question was negative in both batches. The augmented analysis keeps the original 16 endpoint scores and counts each image once. [Terminal validation and per-question counts](terminal_validation.json)

### Independent endpoint review

The [review script](terminal.py) selects the forecast at the exact stop step in all 69 episodes. For partial chunks it indexes the separately saved final forecast by timestamp. Using the last decoded frame instead could include predictions after execution ended. The six offline pages mix 69 such forecasts with 69 real endpoints and 69 matched pairs of earlier executed and reconstructed frames. The earlier pair comes from the last complete endpoint strictly before the stop. This review measures visible goal predicates at one time point. The broader E12 assessment of realistic execution also needs an agreed clip-level rubric.

Give each independent reviewer only the six HTML files in `blind/`. Reviewers should work separately and choose **Unclear** for hidden or ambiguous relations. Each page downloads one JSON. Keep each reviewer's six JSONs in a separate folder. The scorer checks responses against simulator truth for the controls, counts abstentions and withholds forecast comparisons pending validation. Retain the key separately. Resolve the validation criteria, ambiguous cases and reviewer agreement before examining any bucket counts.

Use the [cloud measurement environment](../../docs/corr2_cloud.md) with the repository installed and the assembled results root described below. Only the measurement step needs the pinned Qwen checkpoint and a GPU.

```bash
export PYTHONPATH=scripts:scripts/corr2_confirm
script=experiment_results/lingbot_corr2_cloud/terminal.py
root="$HOME/kv_results/corr2"
out="$HOME/corr2-terminal"
mkdir -p "$out"
python "$script" measure "$root" "$out/margins.json"
python "$script" analyze "$root" "$out/margins.json" "$out/terminal_validation.json"
python "$script" review "$root" "$out/review"
# After receiving one complete independent review
python "$script" score-review "$out/review" "$out/reviewer-1" > "$out/controls-1.json"
```

### Reproduce the follow-up

Use the [cloud setup](../../docs/corr2_cloud.md) measurement environment with the repository installed. The assembled results root must contain `ood_eps/`, `idb_eps/`, `an-ood/measures/` and `an-idb/measures/`. When starting from the handoff ZIP, unpack its 14 batch archives and assemble the episode directories using the hard-link commands in the setup guide. The existing measurement directories supply the tracker and labeler outputs. Run from the repository root in Bash.

```bash
PYTHONPATH=scripts:scripts/corr2_confirm python experiment_results/lingbot_corr2_cloud/analyze_followup.py \
  "$HOME/kv_results/corr2" "$HOME/corr2-followup"
```

The [CPU analysis](analyze_followup.py) checks the episode identities and reproduces both the original 2 px estimate and the all-interval simulator comparison before writing the two JSON files. The original readers and primary outputs remain available for comparison.
