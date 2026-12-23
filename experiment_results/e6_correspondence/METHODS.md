# How to read the E6 comparisons

[Results](README.md) · [Design, checkpoints and file hashes](numbers/design.json) · [Aggregate checks](verify.py) · [Rebuild the figures](figures.py)

We ask what a decoded forecast tells us about the next **executed** motion and the next **simulator event**. A third question concerns what the generated pictures actually depict. The simulator can tell us where the hand went and whether a condition held after execution. It has no state for an unexecuted generated scene. We therefore keep an observer's forecast reading separate from every reference label. Neither the causal contribution of video nor a success improvement from imagining follows from this study.

## Sampling and units

The unit of replication is a physical start within one of the ten fixed LIBERO-10 tasks. Policies, seeds and appearances share it. The two simulators ran in separate environments. We matched the instructions and initial state hashes and paired the noise schedules. Each primary task has three starts with one selected camera change, one texture change and one lighting change, paired with the original scenes. We selected by hash from state indices 35–49. The shifted sample represents these variants only.

| File prefix | Physical starts | Draws per start, policy and appearance | Episodes | What varies |
| --- | ---: | ---: | ---: | --- |
| `primary` | 30 | 2 | 600 | Original paired cohort |
| `third` | Same 30 | 1 | 300 | Further policy noise at fixed starts and appearances |
| `fresh` | 10 additional | 1 | 100 | Next start per task, with a new variant of the corresponding perturbation type |

Each row includes all five policies and two appearances. The 100-case implementation replay used existing recordings. Restored-state branches, demonstrations, re-renders and those replays contribute **zero** additional starts to this table. These numbers stand alone. Do not add them to earlier pilots or assume disjoint initial states with the policies’ training data. Each seed is the base for a sequence of per-replan seeds. See `seed_schedule` in [design.json](numbers/design.json) with zero-based task, slot and draw indices. Fresh starts use the second draw's slot-zero schedule. No result-based replacements were made.

### Pairing and validation

[The archive audit](numbers/paired_scenes.json) reads the original capture metadata, checks the paired observation seeds, action and video noise schedules, initial state identifiers and actual task instruction, then compares stored simulator states at the first recorded step. The `same_reset` count compares rendered front images, not physical state. Success patterns use ordinary then shifted outcomes. For example, `10` is a success only in the ordinary environment. The common-clock check keeps paired replan times up to the end of the shorter observed rollout. It is an offline sensitivity analysis.

We hashed upright 128 × 128 RGB views from the observation records, complete windows, codec controls, decoded forecasts and available final windows. Each panel counts distinct hashes in their union. The training and development indexes cover the earlier observer banks. These checks detect exact image reuse at this resolution. They cannot exclude similar images or overlap with pretraining, and the matched scenes deliberately recur on the third draw. The later supervised fits use cross-fitting as described below.

### What each policy supplies

The [capture harness](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/blob/8f5bfb66956abcdc71773f7b5ca3850d50c20cde/scripts/corr2_capture.py) fixes the scheduling and native inference calls. Checkpoint names link to the actual model revisions. The three numbers are the action horizon, replan stride and last saved aligned forecast step, in commands.

| Condition and checkpoint | Schedule | Source of visual evidence |
| --- | --- | --- |
| [FastWAM Optional IDM](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705) · `libero_optional_idm_2cam224.pt` | 32 / 10 / 8 | Completed visual latents in IDM mode |
| [Faster-WAM](https://huggingface.co/hustvl/FasterWAM/tree/6bf9471ced6919a15ab8fded89f7772f5060c44b) · step 21700 | 32 / 16 / 16 | One-pass future cache. The diagnostic video decode is a proxy. |
| [Long-WAM IDM](https://huggingface.co/Efficient-Large-Model/Long-WAM-LIBERO-IDM/tree/eca2710140fc0d03a2b0259db1d49d5ca60d5122) · `model.pt` | 32 / 10 / 8 | Noisy latents. Extrapolate the last velocity to zero noise and decode after four history latents. The readout is a proxy. |
| [OpenWAM Alpha Sim LIBERO](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-LIBERO/tree/110b07e4d5581c81520a77419cbb0e9371df231b) · step 10690 | 32 / 10 / 8 | Joint video and action denoising |
| [LingBot-VA](https://huggingface.co/robbyant/lingbot-va-posttrain-libero-long/tree/0e89d1e753019988aba484e8da2dc0810e264d9f) · posttrain LIBERO Long | 16 / 16 / 16 | Streaming video with observed history. The measured grid starts after 12 initial actions. |

We used the released LIBERO checkpoints, the loaders’ bfloat16 policy settings and an A100 PCIe 40 GB. The first four policies use 30 settling steps and an execution limit of 700 commands. LingBot-VA uses five settling steps and a limit of 796. Frame indexing includes the opening observation. The models therefore have different opportunities to finish, and the success counts are descriptive. We compare their pathways at common offsets. A mean across pathways describes this panel. Some components use their own arithmetic precision. For each model, `image_size` in the design file means the simulator camera resolution before resizing. The capture revision identifies the underlying repository code. Collection also used study-specific pairing, instrumentation and image analysis. Supplementary recordings saved observed frames around termination. The two follow-ups also recorded the eight commands proposed before a stop, including any unexecuted suffix.

## Gripper motion

The primary test compares the forecast at **each replan** against the hand positions under that same plan at +4 and +8 commands, before replanning again. It omits the initial saved plan to allow a velocity baseline and requires a complete saved window. The longer windows for Faster-WAM and LingBot-VA must still have 16 steps. This drops some observable +8 endpoints and late changes. The event tests below address that loss of coverage.

1. Project the simulator end effector into the upright front view at 128 × 128. Use mean Euclidean distance across the two endpoints, in pixels. The error describes the observed 2D trajectory. It cannot establish the unseen 3D trajectory of the generated scene.
2. For each eligible window find the nearest gripper and object state in the two other starts of the same task, policy, draw and appearance group. Transfer the donor's subsequent 3D end-effector displacement to the test position and reproject. The [lookup implementation](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/blob/8f5bfb66956abcdc71773f7b5ca3850d50c20cde/scripts/corr2/traj.py) searches all eligible donor times. Fresh starts use the original slots one and two. A second reference fits shared velocity coefficients at lags 1, 2, 4 and 8 on the donors, with ridge penalty 0.001.
3. The original readout runs offline CoTracker3 on frames 0, 4 and 8. The exploratory local reader uses a pair of patches centered on the **starting** projection. A shared network predicts movement in both image orders. Half their signed difference is the displacement. It was trained on earlier executions and demonstrations with image translation augmentation. It can benefit from motion priors and cannot be treated as exact ground truth on generated images.
4. Within each model and appearance, average errors within episodes, then over repetitions of each start, starts within task, and finally tasks. The pooled mean weights all ten policy and appearance cells equally. Raw counts count windows. A smaller error is better. **Gain** subtracts forecast error from reference error, so a positive gain favors the forecast.

The descriptive `pathways` split uses the same unfiltered calculation. The three forecast decodes include FastWAM, OpenWAM and LingBot-VA. The two diagnostic decodes include Faster-WAM and Long-WAM. This check was added after the original sample and repeat. Weighting the two estimates by 3/5 and 2/5 recovers the main pooled mean. It investigates sensitivity to including the two proxy measurements and does not compare randomly assigned architectures.

### Why filtering matters

In each [motion file](numbers/primary-motion.json), `forecast` is forecast-track error against projected truth. `tracker` and `roundtrip` use observed and codec-reconstructed clips against the same truth. `tracked` compares the forecast and observed tracks to each other. They can drift together. `local`, `measured` and `codec` are the forecast, real and reconstructed errors of the local reader.

The fixed check keeps intervals with a maximum real tracking residual of at most 2 px across both endpoints. It uses subsequent real observations and is unavailable at decision time. Report the full population, kept set and complement. The other cutoffs test sensitivity only. The difference between filtered and unfiltered gain is the sum of the following terms.

| Term | Calculation |
| --- | --- |
| Lookup error | Kept minus full lookup error |
| Track agreement | Full minus kept forecast-to-observed track distance |
| Reference gap | Full minus kept gap between simulator-referenced error and track-to-track distance |

This identity describes **where** the estimate changes. It does not attribute all the difference to tracking error. We also changed rendered appearance with the physical motion fixed, repeated the original appearance and measured changes in eligibility. [Sensitivity controls](numbers/sensitivity.json) include the common replan prefix across appearances, task omissions and the crossed comparison of selection with each reader.

### Controls given the action plan

An exploratory predictor combines a physical-history model with local visual displacement. The physical model fits velocity and action features then a tree-ensemble residual. Fit the mixing weight on inner training splits. Use held-start predictions and compare no commands, one command and the eight-command prefix. `plan*_gain_local` uses one convex weight. `k*_local_gain` uses an adaptive estimator. These reductions quantify predictive overlap conditional on the estimator. Giving the command plan can reveal most executed motion even if video was crucial to *creating* that plan.

[Restored-state comparisons](numbers/branch_comparison.json) use two new draws from a common input and history. Score the dot product between predicted and actual differences at +4 and +8. Correct assignment requires a positive dot product and awards ties half credit. Predicting zero difference gives a separate baseline. Improvement in squared error is twice the dot product minus squared predicted separation. A correct direction can still overshoot. The scale correction is exploratory and leaves out the scored task. Strict paired controls and rejected attempts remain visible. These branches are drawn from existing episodes and later sites favor moments of change.

## Goal measurements

A task has one or two checked requirements, giving 19 task-specific questions over ten tasks. Where there are two pots, the stove question requires both. We did not collect human labels. The known references are simulator predicates on **execution**. We test the corresponding observed camera and its video-codec reconstruction separately. The latter can lose information. A forecast of a state that never occurred has no simulator label for the scene it depicts.

The task-specific committee combines visual estimates trained on older executions, demonstrations and physical variants. It uses an anchor, preceding image, current query and question identity. The two-of-three rule combines this committee, a residual reader and a separate gripper-aware reader. The rule was chosen after comparing alternatives on the original sample. Scene-calibrated readers can use observations of the same start from other policies. These receive extra information and are inapplicable to the fresh-start test.

For each of 5 policies × 2 appearances × 19 questions, require at least one positive and 50 negative examples. Balanced accuracy is half the sum of sensitivity and specificity. A cell passes only if balanced accuracy is at least 85% and at most 2% of negatives are false positives **on both controls**. The stronger screen additionally requires the two classes each to occur at two or more distinct starts in the initial data. Test that frozen list again without dropping failed or unsupported cells. A single fresh start per task cannot establish two-start support.

* In each [observer file](numbers/primary-observer.json), `controls` contains anonymous pooled cells in the order policy, appearance, positive and negative counts, positive and negative start counts, a vector per method in `methods` order, then two Boolean flags for the original committee and vote screens. Each vector holds real TP and FP followed by reconstruction TP and FP. The additional-start file omits cell detail. `rt` is the round trip through the codec.
* In each [readings file](numbers/primary-readings.json), `transitions` counts executed states from issuance to +8, in order false→false, false→true, true→false, true→true. `positive` counts positive visual calls in the same four groups. `current` uses the current camera. `f0` uses the reconstructed opening. The other two methods query the imagined endpoint. A detected change agrees with an executed switch. An invented switch differs from the initial truth when the executed truth stayed the same. The term describes a prediction mismatch. A forecast can genuinely depict a different outcome.
* `committee_main` and `two_of_three_main` refer to the fixed cell selections. `intersection` uses the common support, irrespective of subsequent performance. `all` preserves every eligible query. Comparing with a constant copy of the known initial answer is a privileged persistence diagnostic. The decoded agreement statistic alone can look high when little changes.

### What can a single draw verify?

In `screen_budget` the original two draws determine the selection list. Split that original sample into two in-sample diagnostics. Use each draw separately to count how often the basic support conditions are even testable. Classify cells with no positives first. Of the rest, classify cells with fewer than 51 observations next, then those with too few negatives. Among cells with adequate evidence, apply both accuracy tests without changing the thresholds. Keep untestable cells in the original denominator. The pooled rate includes every negative on the selected cells. Removing each physical start in turn measures its sensitivity to clustering. This is a descriptive breakdown added after observing the repeat.

The `views` records compare observed or reconstructed +8 decisions against the outcome, using the same four transition categories as the readings. In a cell whose truth flipped, a missed change means the reader gave the old answer. In a stable cell, a false switch means its reading differed from truth. Each shared error is a mismatch in both the control and the forecast on the same question. This diagnostic never substitutes one for the other.

### Three distinct stop tests

The **terminal** test asks if the last recorded state was successful, including all failures. The **adjacent** test asks if a successful stop is accepted and its predecessor one command earlier rejected. **Online** scoring checks the first firing across the observation grid and counts an early call even if the episode later succeeds. These have different histories, populations and operational costs.

[External comparisons](numbers/external.json) identify all public model versions. The single-image Qwen3-VL reference uses the original question and compares next-token answers on a 448-pixel resize of the 128-pixel image. Response counts include individual questions at +8 and, where available, +16 on observed and reconstructed frames, plus real stop questions. A whole-task decision derived from these same answers adds no new responses.

The matched history test uses eight real images. Six span earlier replans, then the common T−4 view and either T−1 or T. The public readers receive the task instruction. Local readers know the task ID. Equal images do not equalize supervision, temporal processing or cost. Robometer uses a final success score above 0.5. RoboProgress requires progress above 0.9 and success above 0.5. RoboReward requires grade 5. The comparison also includes common scalar calibration, two free-answer resolution controls and the native history used outside the matched test. The longer reasoning comparison has its own block counts and missing-answer bounds. These protocols measure suitability for this decision. They are not official reward leaderboards.

### External checkpoints and input budgets

| Reference | Evidence and decision used here |
| --- | --- |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) | One image, one yes/no question. The local committee also uses earlier views and task-specific supervision. |
| [Robometer 4B](https://huggingface.co/robometer/Robometer-4B/tree/beef63bc914c5c189329d49c6d712d96d632aa34) | Read the last success estimate on eight images. |
| [RoboProgress 4B](https://huggingface.co/paulpacaud/RoboProgress-Qwen3VL-4B/tree/8bfca88687c42c282b317d6f93e79e68913a683e) | Require both final progress and success on the same ordered photographs. |
| [RoboReward 4B](https://huggingface.co/teetone/RoboReward-4B/tree/4dec8af8d89d214de7028d70f9f9aee3b3a44c3d) | Compare next-token scores for grades 1–5. Grade 5 must beat all others. We additionally tested free answers. |
| [Robotic Reward-R1](https://huggingface.co/pkulium/RoboReward-R1/tree/f6183d3fb865899539bc6454846c77bdc1eb17b4) | A separate longer video test. Use the checkpoint prompt and require a single final tagged grade 5. Bound malformed responses as missing decisions. |

The [Robotic Reward-R1 paper](https://arxiv.org/abs/2612.19314) finds that clip construction affects success detection. We used up to 32 observed replan images including reset, equally spaced over the recorded list before T−1, plus T−1 or T. We resized the upright archived photographs to 512 × 512 and used 2 fps metadata. Unlike the eight-photo comparison, this reader sees a longer history and uses a different input size and compression path. Greedy generation in Transformers uses bfloat16, incremental decoding, a cap of 2,048 tokens and a stop at the closing answer tag. An initial run with token caching disabled was stopped during the first pair before it wrote any grades. All scored pairs use the same cache setting. No model explanations are scored. This setup is specific to the available capture grid.

We fixed six blocks of 100 primary episodes, each covering every task, policy and appearance. Rotate the original three start slots by task within each draw. Blocks run in draw order and the same cases pair the local and external decisions. Keep missing and partial cases in the coverage counts. The test measures behavior under the listed inputs. Public and local models differ in training, which precludes a claim of general state-of-the-art performance.

### Combining model scores

[Calibrated stop tests](numbers/terminal.json) use a logistic fit to the two RoboProgress logits, the three local scores or both sets. The downstream training fold excludes the scored task and policy and uses the first three policy families only. Each loss gives half its mass to successful stops. The other half goes to failed stops, their counterpart in the adjacent test (the frame immediately before a successful stop), or a balanced mixture of those two negative classes. The first criterion requires higher stop balanced accuracy than both components in the full and transfer samples. The second requires more correct adjacent pairs without a higher failure false-positive rate than either component, in both samples.

**How we resolved ties.** On the third draw, the local and combined rules each got 124 of 256 adjacent pairs right. On the new scenes they each got 43 of 88 right. In both cases subtraction of floating-point rates gave a positive difference smaller than 2 × 10⁻¹⁶. We recomputed all counts from the preserved scores at the original threshold. On shared denominators the joint test compares correct-pair counts and false-alarm counts directly. We compare balanced accuracy by cross-multiplying the integer counts. The repeat fails the strict criterion even though the combined fit prevented one false alarm. The `count_audit` fields in [terminal.json](numbers/terminal.json) record the initial flags and corrections. The reported `criteria` use the exact test throughout.

## Predicting execution events

[Prediction files](numbers/primary-prediction.json) answer a separate question. Does adding a view of a future improve an independent prediction of a physical event? `transfer` pools OpenWAM and LingBot-VA. These policies were excluded from the fitted downstream predictors. Earlier vision models had seen the task classes and some earlier LingBot-VA records. This split does not imply unseen foundation-model data. `idb` means ordinary LIBERO and `ood` refers to the matched appearance shift.

| Key | Population and comparison |
| --- | --- |
| `finish_eight` | First task success within eight commands. Compare current physical information, first command and opening scores against the same information plus forecast evidence. Include early successes. A timeout before eight is censored. |
| `finish_next` | Success by the next replan, using the same scores. A native stride can exceed eight. |
| `conditional_timing` | Among successes within eight, compare prediction of a first-half finish from the endpoint with and without the midpoint. This conditions on success. |
| `change_complete` | One question per later complete plan. Compare knowledge of current truth, state, eight commands and decoded hand displacement with the addition of visual goal scores. |
| `change_with_stops` | Image-based test including early stops. Compare a repeated opening with the future query. |
| `change_issued` | Command-controlled comparison after the initial plan. Full proposed prefixes were saved only in the two later panels. In the original cohort only complete plans have that prefix. |

For short successful plans the wider test carries the true successful state to +8 by convention. No future camera observation is invented. A timeout with insufficient exposure stays unknown. The actual clock, observed suffix length and future execution are withheld from prediction. A plan can terminate a task without appearing among the complete visual controls.

Average precision (AP) integrates precision at increases in recall, grouping ties. Brier error is mean squared probability error. Higher AP and lower Brier error favor the added evidence. Counts at the fixed decision threshold complement AP. `pr_counts` gives only cumulative positive and returned counts at changes of recall for the transfer group. `sse` holds negative-class and positive-class squared error sums. They let the verifier recompute AP and Brier error without disclosing scores.

### Completion given all proposed actions

**Batch check.** The original complete-window calculation and the fixed batches used for issued plans can yield slightly different ranks even on shared queries. We reran the original predictor on the archived inputs and recovered the saved scores. The fixed calculation used batches of twelve, with the same eight commands and 111 history features at each shared plan. Replacing the other images in a batch left each tested readout unchanged. Relative to the original batch layout, neither tree changed a decision at the 0.5 threshold. Individual scores did move, by as much as 0.1742 in the reference on the third draw. In the original transfer cohort the reference AP was 0.216536 in the complete analysis and 0.216493 in the issued analysis, which rounds differently at three decimals. The public tables retain both values. See the [issued_batches checks](numbers/sensitivity.json) for the per-panel maxima and denominators.

**Scene identifiers.** Two offline joins initially used different path prefixes for the new scenes. We aligned those identifiers and checked the entire command and history arrays on the 2,521 shared windows. The second join reproduced the identical blind table for the five final observations in each new episode before opening the simulator labels. No start, target, model score or decision rule was replaced.

For the third draw we made a separate comparison, `condition_on_issued`. Save the commands **at issuance**, including any proposed suffix after an early stop. Check every executed prefix against the archive. Truncating the command array at success would reveal when the episode ended. This experiment uses physical information through issuance, past and current readings, and opening-frame scores. Compare adding forecast scores at +4 and +8 with zero, one or all eight proposed commands already known. A fourth reference also summarizes the eight-command sequence. Each version uses the same outcome and censoring rule as `finish_eight`.

Only this additional comparison fits these completion estimators on the third draw itself. For every scored fold, exclude the tested task, every one of its starts and the scored policy. Only examples from FastWAM, Faster-WAM and Long-WAM enter these fits. The visual readers remain frozen. The main estimator uses boosted trees with eight commands. The `lr_` variants use logistic regression. Neither model sees the length of the executed suffix. Keep this separate from the fixed predictors used for the main replication.

### Which object does the score refer to?

The `roles` comparison uses the same queries as `change_issued`. A stronger reference identifies which physical objects enter each goal. It includes the subject and landmark positions, relative motion, requirement type, current truths, opening image evidence, proposed commands and decoded hand displacement. For two requirements it includes both roles. The four tree predictors differ in the additional visual evidence.

- `physical` uses this reference alone.
- `anonymous` adds both forecast score sets sorted by their final margin, hiding which score was assigned to which requirement. A score may still correlate with object identity.
- `queried` adds just the scores of the requirement being tested.
- `ordered` supplies both sets in their correct roles.

In `unknown`, downstream fitting excludes the entire scored task. In `familiar`, the same task at other starts can be used, excluding the held start slot across appearances. The new scenes use all original slots in that second setting. The scored policy is always excluded. Only the three development policies contribute downstream training rows. This comparison was specified after observing the original results and before the follow-ups. It changes both the physical features and the training split relative to the simpler baseline.

The main follow-up for this comparison is the third draw with familiar tasks. We require ordered scores to increase AP and decrease Brier error in OpenWAM, LingBot-VA **and** their pooled sample. We check each criterion against the physical reference and against anonymous scores. The latter is a specificity test. Either test can fail. A point-estimate rule does not establish statistical significance. Differences always subtract the named control from the ordered arm. Subsets with fewer than two contributing episodes are omitted.

### How do short plans affect this comparison?

We added an exploratory analysis after seeing the third draw, before scoring the ten additional starts. The [outcome_support table](numbers/sensitivity.json) retains the same individual scores throughout. Begin with complete windows. Add the +8 outcomes that were recorded despite a shorter native plan. Finally add episodes that finished before +8, carrying the terminal success state forward. Neither the score nor the predictor sees the eventual stopping time. Truncated failures without a known endpoint remain censored. The original two draws support only the first set for this analysis.

Recompute AP on every pooled set. Each disjoint group's contribution to the final Brier error is its sum of squared errors divided by the final eligible count. For the change in the assigned-minus-sorted gap, subtract the complete-window gap from the final gap within each matched resample. A change in the gap can reflect the event mix and does not identify why an object matters to a policy.

### Timing among successful plans

At the final decision of each successful episode, keep those with a first success within eight commands. Compare increases in the whole-task visual score from the decoded opening to +4 and from +4 to +8. The true bin is 1–4 or 5–8. A tie within 0.000001 earns half credit. The grey reference always picks the more common half in that row. It uses the observed class counts. For Faster-WAM and LingBot-VA we also show four bins to command 16 in `matched_timing`. A clip earns one comparison against each rival bin. Its rank is the fraction of rivals beaten with half credit for ties. The other fixed rules rank bins from earliest to latest and vice versa.

For each pair of plans in the same task, policy and appearance group with different completion bins, compute the mean rise in the two actual bins. Subtract the mean rise after exchanging the bins. Score positive differences above 0.000001 as one, differences below −0.000001 as zero and ties as one half. A straight line between each clip's endpoints always ties. Average over pairs per group, groups per task and tasks with support. Pairs share plans. We resample starts and weight pairs by the product of endpoint multiplicities. The disjoint comparison omits pairs from the same start. A resampled group with no contrasting pair drops out of that resample. The reported support counts the fraction retaining a comparison and average number of supported tasks. One fresh start per task precludes matching within a group.

In `conditional_timing` compare two ridge logistic regressions on the same selected finishes. Both know the physical history, current and initial decoded scores, endpoint scores, their changes and the first command. Add the midpoint to one. Train on the three development policies with the evaluated policy and task excluded. Hold this fit fixed across panels. The eight-command version uses the separate third-draw training scheme. The target is early completion given success within eight commands. This selection cannot establish that the video caused the behavior or that the robot recognizes success.

## Uncertainty and limits

Where shown, 95% percentile intervals resample the three starts within each fixed task 10,000 times, keeping policies, draws and appearances paired. The donor pool and trained fits are fixed. These intervals do not include new tasks, re-fitting or correction for the many analyses. For fresh starts, a leave-one-task range shows sensitivity to dropping a task. It is not a confidence interval. Failure rates on ordinary scenes can be unstable near a ceiling. Some strata have no failures and no defined specificity.

The motion comparison and cutoff preceded data collection. The local reader, additional predictive controls and model combinations followed inspection of parts of the original cohort. Their follow-up checks kept the existing results and selections separate. File and protocol hashes document local integrity, not public preregistration. This aggregate release allows arithmetic verification and figure regeneration. [The pooled check](uncertainty.py) also reconstructs the motion intervals and [paired changes](numbers/paired_changes.json). Each item in `pooled_means` averages multiple trials across policies. Consecutive groups of three are the matched starts for one task, with one item per task for fresh scenes. Their order is paired across the first two panels. Reproducing inference, re-fitting the observers or recomputing other cluster intervals requires the separate study archive.
