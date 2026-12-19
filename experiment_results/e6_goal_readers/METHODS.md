# How we tested automatic goal readings

The unit of a goal reading is **one requirement in one image stream at one planning instant**. We distinguished four outcomes.

| Outcome | Source of the answer | Example of an appropriate comparison |
|---|---|---|
| Physical benchmark state | Simulator predicates on the actual execution | Can a reader tell that the mug is on its plate? |
| Evidence in a generated picture | A visual estimate | Does its reading predict a change in the subsequent execution? |
| Whole-task completion in an episode | First simulator success, or timeout | Did the policy ever satisfy all the requirements together? |
| Plausible completion in an imagined video | Would need independent validation in that domain | Which E12 bucket could this episode occupy? |

A policy can imagine a different outcome from the one it executes. Treating the executed state as the answer to what its forecast depicts would make genuine disagreement indistinguishable from measurement error. We use the simulator for images that we can trace back to a known state. For a generated forecast we report **agreement with execution**. We do not assign ground truth to its content.

## Cohorts and dependence

We fixed the decisions in stages in local records. We knew the results of the [prior E6 study](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/blob/0cb05ecf04a8ad3fc4f5aa488aa7c02f69066877/experiment_results/e6_correspondence/METHODS.md). The rollout pair selection preceded the adapted-model queries, the choice of template preceded scoring that screen, and we fixed the new reader on development data before evaluating it on the extra scenes. The new episodes use starts selected independently of their outcomes. These records document the sequence of decisions. They were not a public preregistration. Earlier results informed which questions we asked.

| Sample | Role | Interpretation |
|---|---|---|
| 96 demonstration pairs | Choose prompts on 80 spatial pairs. Set aside 16 switch pairs. | Development only |
| 120 earlier execution pairs, two streams | Test the chosen off-the-shelf reader | Drawn from the original episodes. Two appearances and several policies can share a physical start. |
| 120 restored demonstrations, two appearances | Distinguish the command before a change from the first command after it | 430 eligible condition pairs. Appearance variants repeat the same physics. |
| Earlier 600 episodes and 300 repeats | Old-reader references and a source of supervised controls | 30 physical starts on ten tasks. The repeats reuse them. |
| Earlier 100 extra episodes | Replay checks and retrospective evidence for the new reader | Ten additional starts. Past aggregate results were known. |
| New 600 episodes | Prospective test of the locked reader and a prediction replication | Six further starts for each of ten familiar tasks. Each start occurs under five policies and two appearances. |
| Later 200 episodes | Test the locked change and camera comparisons on [additional starts](HELD.md) | Two unused starts per task under the same five policies and both appearances. The [stopping-time](ENDINGS.md) and [tool-assisted](SUPERVISION.md) analyses reuse these executions. |

We do not add counts from overlapping panels. The live tasks are the ten long-horizon tasks of LIBERO, paired with specific appearance changes from LIBERO-Plus. The selected perturbations do not represent the entire suite or a transfer to new skills. `idb` denotes the ordinary appearance. `ood` denotes the matched alternative.

### New starts

For each zero-based task, we sorted initial state indices 35–49 by ascending SHA-256 of the UTF-8 string `e6-15dec-v1:{task}|{index}`. The first three were the original starts and the fourth the earlier extra start. We took positions five through ten without replacement. We checked the hashes of all initial states, the base instruction and variant tables before loading the policies. The effective base seed for the new schedule is `400000 + 6000 × task + 1000 × slot`, with slots 0–5. The successive plan calls increment it by one. We share this schedule across policies and appearances. The same integer seed cannot equate different generative processes.

We cycled camera, background and lighting by `(task + slot) mod 3`. We excluded reserved settings from earlier assignments, demonstration renders and the existing rescue list. For task 7, two lighting slots had no available setting under this rule. We used the prespecified fallback of another camera setting. This left 22 camera, 20 background and 18 lighting assignments across the 60 starts.

For the later 200 episodes we continued down that same order to positions eleven and twelve. We checked that the initial-state hashes did not appear in any preceding execution panel. With slots 0 and 1 we used `500000 + 6000 × task + 1000 × slot`, cycling the requested category again from slot 0. We took the first remaining eligible variant, falling back to camera when necessary. The resulting assignments cover nine camera, six background and five lighting variants. The [additional decisions](DECISIONS.md) describe what was fixed before these rollouts. The [supervisor comparison](SUPERVISION_PLAN.md) was specified while these runs were in progress.

We used the [pinned capture code](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/blob/8f5bfb66956abcdc71773f7b5ca3850d50c20cde/scripts/corr2_capture.py) with the bfloat16 policy configuration. The table gives the lengths in commands. The aligned endpoint is the last common sample used by that model in the original archive. For comparability we read command eight from each stream.

| Policy | Action horizon | Replan stride | Aligned endpoint | What was decoded? |
|---|---:|---:|---:|---|
| [FastWAM Optional IDM](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705) | 32 | 10 | 8 | Generated visual latents in IDM mode |
| [OpenWAM Alpha Sim](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-LIBERO/tree/110b07e4d5581c81520a77419cbb0e9371df231b) | 32 | 10 | 8 | Jointly denoised video |
| [LingBot-VA](https://huggingface.co/robbyant/lingbot-va-posttrain-libero-long/tree/0e89d1e753019988aba484e8da2dc0810e264d9f) | 16 | 16 | 16 | Streaming predictions after an initial 12 commands |
| [Faster-WAM](https://huggingface.co/hustvl/FasterWAM/tree/6bf9471ced6919a15ab8fded89f7772f5060c44b) | 32 | 16 | 16 | Diagnostic decode from a one-pass cache |
| [Long-WAM IDM](https://huggingface.co/Efficient-Large-Model/Long-WAM-LIBERO-IDM/tree/eca2710140fc0d03a2b0259db1d49d5ca60d5122) | 32 | 10 | 8 | Diagnostic extrapolation from noisy latents after four history latents |

The diagnostic decodes are proxies for internal representations. LingBot-VA had five settling commands and a 796-command limit. The other policies had 30 and 700 respectively. The different schedules change the number of opportunities to observe a transition and finish each task. Counts of completed episodes describe this collection.

### Which requirements?

The simulator has 19 task-specific visual checks, mapped to 17 shared questions. Tasks 0 and 7 share one check and tasks 1 and 7 share another. Within a task, indices 0 and 1 follow the table. The black-book task has one check. In task 8 the first check requires both pots to satisfy their individual simulator predicates.

| Task | First check | Second check |
|---:|---|---|
| 0 | Soup can in basket | Tomato sauce in basket |
| 1 | Cream cheese in basket | Butter in basket |
| 2 | Stove on | Moka pot on stove |
| 3 | Bottom drawer closed | Black bowl in bottom drawer |
| 4 | White mug on left plate | Yellow and white mug on right plate |
| 5 | Black book in back compartment of caddy | — |
| 6 | White mug on plate | Pudding in designated region to right of plate |
| 7 | Soup can in basket | Cream cheese in basket |
| 8 | Both moka pots on stove | Stove on |
| 9 | Yellow and white mug in microwave | Microwave door closed |

We use upright 128 × 128 front views. `real` is the rendered execution, `rt` is the same observation after encoding and decoding it with the corresponding video codec, and `imag` is the forecast. State and codec observations share labels. A matched round trip tests robustness to a reconstruction. It does not recreate every artifact of a free forecast.

## Off-the-shelf readers

### Endpoint prompts

We fed each image or history to a fresh query. We withheld the correct answer, other endpoint, time, episode outcome and previous responses. For the two ambiguous shorthand questions we asked explicitly whether both pots were on the stove and whether the pudding was in the designated area. For a single image we prefaced the question with “Look at this image.” For a history we showed the opening, +4 and +8 chronologically and asked about the last one.

* **Brief** asks the question and requests exactly one word from Yes, No and Unknown.
* **Strict** explains that proximity, hovering and approach do not count. It reserves Unknown for occlusion.
* **Task** frames the condition as a robot goal and asks if the final view already satisfies it.
* **Focus**, available for Molmo3, first asks for the destination point. We crop a square spanning five eighths of the image width, clamp it within the frame, resize with bicubic interpolation and show the original and crop. Without exactly one valid point, we use the center. We test the brief and strict wording.

We used the first token from the full vocabulary. Invalid tokens and Unknown count as unanswered. The restricted three-way sensitivity analysis chooses among the three scores when the original token is invalid. A pre-scoring audit found a tie-handling bug. The original analysis re-sorted the three answer columns and sometimes broke a BF16 tie differently from the model. We corrected it to use the actual token before scoring the rollout screen. This changed the development totals for RoboJudge from 30 to 28 and the first three-model vote from 32 to 31 correct pairs out of 80. It left the selected templates unchanged.

### Choosing once, then testing

For each of tasks 0, 2, 3, 4, 6 and 9 we used demonstrations 1–16 and the first negative-to-positive pair among their sampled frames. We used the first check in the table except for the bowl in task 3. We reserved task 2 as a non-spatial check. Among 80 spatial pairs we ranked model settings by both endpoints correct, then fewer false positives, fewer unanswered queries and lexical order. We required at least one valid token. We used the same rule for the single winner, adding a vote among the best three distinct readers. Each vote needs a strict majority of all members. A three-frame history is a secondary diagnostic since the development pairs did not have this same history schedule.

The rollout screen used the first false-to-true transition between consecutive **sampled +8 endpoints** on the same six checks. The negative and positive endpoints may therefore be many commands apart. Among 319 eligible episodes we chose two per policy, appearance and task by salted hash, preferring distinct starts. These 120 selected episodes came from 18 physical starts. We never used a reader score to include or drop a pair. The two views of the same 120 pairs generate 480 queries.

For each stream we compared the primary setting to the stronger of the previous committee and the previous two-of-three vote. The same ranking chose the stronger comparison. The gate required at least five **additional** fully correct pairs out of 100 spatial pairs, no extra false positives, and answers on at least 80 of each class. It had to pass for both streams. This was an operational adoption rule. We retained all templates, both inputs, the 20 switch pairs per stream, and all abstentions. An unanswered endpoint loses the pair.

### Hard transitions

We restored demonstration state sequences 35–49 for each task in two appearances. IDs 35–37 supplied development data, and IDs 38–49 supplied the separate diagnostic. We evaluated the benchmark goals after state restoration and checked the success condition. We checked that the state and truth sequences matched across appearances. We selected the first false-to-true transition with at least nine earlier commands and compared the frame immediately before it with the frame at onset.

Of 456 possible checks, 24 switch checks in task 8 and two paired-pot checks had no eligible onset. This left 430 pairs, or 860 independent queries to a reader. These calls are statistically dependent within demonstration. The additional tests replace the central 48 × 48 pixels of the final image with gray or ask the other task question on the identical image. We ask the other question only for the 406 endpoints where the two answers differ. This last check tests question specificity. Some of the alternatives are a different relation or appliance state.

### Decision rules for the larger study

For each policy, appearance, task and requirement we tabulate the two controls separately. There are 5 × 2 × 19 = 190 cells. We retain both the earlier and stricter rules.

1. The earlier rule requires at least 50 negatives and a positive, false-positive rate at most 2%, and balanced accuracy at least 85%. Balanced accuracy averages sensitivity and specificity.
2. The stricter rule additionally requires at least two distinct physical starts in each class. Every threshold must hold on both streams.
3. For a reader allowed to abstain, count evidence among answered queries. Require at least 80% coverage in each true class and at least 50 **answered** negatives in each stream. Report errors, answered coverage and the best and worst possible whole-sample accuracy.

We report cells without enough examples separately from performance failures. These rules describe observed performance and support. Repeated frames within a start cannot provide a precise independent estimate of a 2% risk. We also check what fraction of queries would remain eligible if we excluded their start before applying the rule. This avoids using the same start to decide eligibility and measure agreement. A cell clearing a control check gives no independent guarantee on freely generated images.

## New simulator-supervised readers

Each network reads images and returns 17 logits. A lookup selects the one or two applicable scores. We never feed simulator state, action, task success, stop time, policy identity, episode length or a future executed frame to these networks. A calibrated score of exactly zero counts as negative. Scores can be useful predictors even when those discrete decisions fail.

### Training and development inputs

We removed the 120 pilot episodes from the earlier 900. For the remaining episodes we assigned physical slots 0–1 to fitting (321 original episodes and 200 repeats) and slot 2 to development (159 and 100). The other episodes on a pilot start can still contribute controls to this supervised analysis. We never treat this analysis as independent evidence on the pilot. No image from a generated forecast gets a simulator training label.

The base training selection also used an earlier bank of rendered demonstrations numbered 0–34, excluding 7 and 8. Those numbers identify trajectories in demonstration files, **not** initial states in the policy benchmark. The same numerical index does not guarantee a matched state. We checked exact hashes of decoded 128 × 128 training images against development and restored demonstration controls. We excluded fitting rows containing a match. We also audited exact matches when measuring the locked reader. A byte check cannot detect approximate matches or establish which images pretrained policies saw.

There were 185,936 eligible base training rows and 6,822 adjacent transition pairs. Each row can have one or two applicable checks. For the main balanced sampler a batch of 192 consists of 48 bank rows, 48 rollout controls, 24 shorter prefixes, 24 positive examples and 24 pairs spanning adjacent changes. The alternative sampler removes oversampling of positives and change pairs. The supplemental interventions replace portions of the bank or control slices.

For ordinary windows the four input positions are the episode anchor, current opening, midpoint and endpoint. The single-image reader uses only the last picture. The difference variant concatenates that picture with its differences from the three earlier pictures. Short inputs omit the difference from the opening. The history variant stacks all four images. The codec and forecast streams share the codec anchor. Terminal histories have the same look-back schedule relative to each endpoint, using offsets −7, −4 and 0 in addition to a fixed anchor.

### Candidate families

| ID | Experiment |
|---|---|
| v01–v06 | Residual convolutional classifier on one RGB image, differences, differences without ranking, stacked history, short differences, and differences with the alternative sampler |
| v07–v10 | Fixed [ALPS](https://github.com/UCSC-VLAA/ALPS) or [DINOv2](https://huggingface.co/facebook/dinov2-base) features, each with single-frame and difference inputs. Only the projection and head adapt to this data. |
| v11–v16 | Requirement-specific spatial attention. Compare v11 and v12 to add pose supervision. v13 drops ranking, v14 changes random seed, v15 uses one picture, v16 stacks the history. |
| v17–v20 | A shared encoder processes each image. v18 adds per-frame state and transition losses to v17. v19 additionally penalizes disagreement between matched render and codec scores. v20 repeats this combination with another seed. |
| v21–v25 | Add previously rendered simulator interventions to the v01 design. v21 uses fixed-arm pairs, v22 uses short rollouts, v23 uses both, v24 adds a contrast and a consistency loss, and v25 repeats v24 with another seed. |

For the frozen encoders we resampled the same 128-square source pixels to 224 for ALPS and 196 for DINOv2. Both give a 14 × 14 patch grid. We applied ImageNet normalization, layer normalization across each feature token and a regularized 128-dimensional whitening projection estimated on 1,024 training images. Comparisons to the RGB runs change the representation and augmentation. The original ALPS task and our binary questions have different targets.

The spatial losses use auxiliary simulator information only during training. We used target maps for the gripper and moving objects when available, plus aperture and relative height targets. The two-pot check can have two centers. The added loss is 0.085 times the spatial KL divergence plus 0.115 times the smoothed absolute regression loss. These weights are zero in v11. The model benefits from privileged supervision in training. At test time it must infer these values from images.

After inspecting the earliest development errors, we added a comparison using 9,158 simulator pairs and 48,824 images from short branches. In each static pair, one requirement flips when an object moves to a recorded pose or an articulated joint changes. The robot pose is fixed. The short branches use an ordinary demonstration, a lateral shift, a pause and lift, an early release or a deflection. They give the reader different ways to encounter a nearly satisfied condition. These inputs train a reader and do not alter the five evaluated policies. A rendered pose can pass a collision check without being dynamically reachable.

We used masked binary cross-entropy over applicable requirements. For an adjacent pair with signed label change `d` in {−1, +1}, the ranking term is `softplus(0.7 − d × (later_logit − earlier_logit))`. Its usual weight is 0.16. The base optimizer is AdamW with a peak learning rate of 0.002, weight decay 0.025, warm-up over 8% of the steps, cosine decay and gradient norm clipping at 3. We used averaged weights, BF16 autocast and the recorded random seeds. Reported development runs include alternatives that performed poorly.

### Locking the reader

Development scoring uses 26,370 condition checks on complete +8 windows, 976 on the two exact terminal positions and 4,596 from restored development trajectories. These are the three sets used for selection. An additional 100 terminal reconstruction checks in the development array receive zero weight. We assign 40% of the initial weight to the +8 set, 35% to equal class weights within that set, 15% to the terminal positions and 10% to restored trajectories. False positives then cost twice as much as misses.

We compared 25 single models, all 300 equal-weight pairs, all 2,300 triples and the full average. We clipped each logit to [−10, 10] before averaging. For each candidate we searched thresholds from −3 to 4 in steps of 0.125. Write `L(c)` for total weighted mistakes with a common threshold, `L_j(c)` for the contribution of shared question j, and `m_j` for its total weight.

1. Minimize `L(c) + 0.00045 c²` for the common threshold `c0`.
2. Minimize `L_j(c) + 0.0018 m_j (c − c0)² + 0.00004 c²` separately. Use the common threshold when the development mass is zero. In a tie take the smaller threshold.
3. Rank by 25% of the first penalized minimum plus 75% of the weighted mistakes with the separate thresholds. Break ties by fewer members and then by identifier.
4. For selective readings, sort absolute margins on regular development examples of each class. Use the smaller value at zero-based index `floor(0.1 × class size)`. Abstain when the absolute margin is strictly smaller than that value. Report the resulting coverage on held examples.

We used one winner for the prospective comparison. Only development data determine thresholds and ensemble membership. Searching 2,626 alternatives can overfit development. A test comparison involving an individual alternative remains diagnostic.

### Development record and independent check

The search selected v06, v23 and v24 with 5,670,822 parameters in total. One member compares images over time. Both others read a single photograph. We fixed their equal weights, 17 decision thresholds and abstention band before the new collection. The earlier v01 endpoint timing test had already exposed aggregate errors for that baseline on a separate set of demonstration transitions. The selection program did not use those outcomes.

| Development method | False positives at +8 | Misses at +8 | All errors at +8 | Errors near termination | Errors on restored demonstrations |
|---|---:|---:|---:|---:|---:|
| Single image, v01 | 541 | 463 | 1,004 | 148 | 232 |
| Alternative sampler, v06 | 698 | 475 | 1,173 | 138 | 249 |
| Spatial attention, v15 | 241 | 477 | 718 | 133 | 201 |
| Fixed robot pose, v21 | 196 | 447 | 643 | 149 | 263 |
| Short rollouts, v22 | 489 | 543 | 1,032 | 142 | 221 |
| Both sources, v23 | 176 | 387 | 563 | 146 | 206 |
| Both with pair losses, v24 | 127 | 375 | 502 | 139 | 212 |
| Second seed of v24, v25 | 174 | 396 | 570 | 139 | 229 |
| Selected average | **68** | **366** | **434** | **127** | **216** |

The regular grid has 19,238 negatives and 7,132 positives. Near termination the denominator is 976. Restored demonstrations contribute 4,596 readings. The selected average reduced the number of regular errors relative to v01 by 56.8%, compared with 14.2% near termination. This contrast motivated keeping the harder test visible. All of these counts concern development. The individual v06 result also illustrates why adding a model to the average need not mean it performs well alone.

The [selection record](numbers/selection.json) includes every individual run, the top five, the all-model average and minima at each ensemble size. [calibration.py](calibration.py) re-ranks all 2,626 stored losses. The [calibration counts](numbers/calibration.json) give the winning ensemble's error curve for each of the 17 questions in each of the six phase–class groups. Each curve stores the initial count followed by changes indexed by threshold. From these counts the script recomputes the common cutoff, the individual cutoffs, their error totals and selection loss. It also checks the rank of each class's abstention cutoff. The loss array follows lexicographic combinations of the 25 model IDs in size order 1, 2, 3, 25.

We separately recalculated all objectives using cumulative histograms on the original development predictions. The two implementations agreed on the top five. Their largest absolute difference was 3.61 × 10⁻¹⁶. The aggregate replay cannot reconstruct a new model's predictions. The SHA-256 of the local selection record is `cd815d6f8008bccc67538a5bcc99e407f18deee71c53c83fea831250fa399b04`.

## Outcomes and uncertainty

The primary supervised comparison counts all erroneous condition calls in the two matched control streams at +8. The prior reference takes a two-of-three vote, with the previous committee shown separately. We replayed those decisions on the earlier 100 additional episodes before using the reference on the new sample. Neither method is a published universal baseline. They differ in architecture, training information and temporal access.

For a successful episode the exact transition test requires a definite negative on the penultimate command and a definite positive on the final one. The task is a conjunction. A false condition gives a negative, success requires every condition to be true, and everything else is unknown. Timeouts get a separate check for false alarms. We also count any early positive on the regular observation schedule. The last executed pair may occur outside a complete planning window. We report where the last success occurred instead of treating every final change as observable at a regular +8 endpoint.

We resample the six physical starts with replacement inside each of the ten tasks, 10,000 times. All model, appearance, condition and time measurements for a start remain together. The main paired error contrast weights every applicable decision equally. The equal-start sensitivity weights each start's accuracy gain equally. We also resample tasks and omit each task in turn. Intervals are percentile ranges conditional on the fitted systems. They omit model training variation, and the task-level calculation has only ten tasks. Other subgroup contrasts are descriptive. We did not use a multiple-testing correction to turn them into confirmatory claims.

For an imagined forecast, we retain both the estimate and any abstention. A correct prediction of the resulting execution can come from an inaccurate interpretation of the picture. Conversely a well-read forecast can disagree with execution. We compare these readings against simply copying the current state or the opening scores. **We cannot turn those agreements into counts of correct imagined episodes.** Marginal E12 limits run from zero to the appropriate number of actual successes or failures. Two buckets sharing the same observed outcome must sum to that total.
