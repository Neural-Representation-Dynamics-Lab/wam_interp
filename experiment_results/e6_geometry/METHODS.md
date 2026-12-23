# How we tested the image readers

**Can an image reader identify the first command on which all task conditions become true?** The hard comparison is between the last unsuccessful observation and the first successful one. A policy that times out can spend its final seconds far from the goal. Distinguishing a success from those endings tests a different ability.

The two new ingredients are supervision from continuous physical distances and learned image regions for the objects involved. We also retrained the hard-negative Qwen reader from [Praneeth's PR 56](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/pull/56). No new human annotations enter any stage.

## Which data played which role?

Each physical start appears with all five policies under an ordinary LIBERO-10 appearance and a matched LIBERO-Plus appearance. An attempt is one policy run. The three repetitions in the first row share initial states. A start never changes roles.

| Source | Physical starts | Attempts | Role |
| --- | ---: | ---: | --- |
| Earlier E6 panel with three policy seeds | 30 | 900 | Fit |
| Earlier additional starts | 10 | 100 | Fit |
| First four slots of the earlier 600 | 40 | 400 | Fit |
| Last two slots of the earlier 600 | 20 | 200 | Development and calibration |
| Prior [E6.17 replication](../e6_goal_readers/HELD.md) | 20 | 200 | Recheck on starts with published baseline results |
| Last three unused slots per task | 30 | 300 | Prospective confirmation |

The 1,800 earlier attempts are reused. Performance on the development and prior panels must be interpreted with that history in mind. The 300 fresh attempts test new starts and new appearance settings on the same ten familiar tasks. The new settings cover 12 camera, nine background and nine lighting changes, each shared across five policies. This is a paired appearance comparison, not a full LIBERO-Plus evaluation.

We used the [previous hash order](../../scripts/e6_geometry/capture.py) over initial states 35–49 of each task. The [variant table](../../scripts/e6_geometry/variants.json) fixes one variant per state. The assignment receipt predates collection of the fresh panel. A slot is tied to its task, state hash, original instruction and effective policy seed. All policies and both appearances of a slot stay together. No success-based substitutions are permitted. See the [initial protocol](../../scripts/e6_geometry/PROTOCOL.md), [analysis supplement](../../scripts/e6_geometry/ANALYSIS.md), [assignment receipt](numbers/cohort.json) and [fitted readers and cutoffs](numbers/lock.json). These are project records. Development informed the choice of controls.

### Execution settings

The [checkpoint manifests](numbers/policies.json) and the [original capture settings](../e6_goal_readers/METHODS.md) identify the five LIBERO policies. The new recordings use a 40 GB NVIDIA A100 PCIe, CUDA 12.8, bfloat16 policy inference and MuJoCo 3.3.2. The [reader](numbers/reader_env.json) and [simulator](numbers/simulator_env.json) use separate Python environments. The small networks use bfloat16 autocast on the GPU. The CPU reader uses float32.

| Policy | Revision prefix | Horizon / replan in commands | Source of the forecast |
| --- | --- | ---: | --- |
| FastWAM Optional IDM | `8eaceeb2` | 32 / 10 | Generated visual latents |
| OpenWAM Alpha Sim | `110b07e4` | 32 / 10 | Jointly denoised video |
| LingBot-VA | `0e89d1e7` | 16 / 16 | Streaming prediction with an initial 12 commands |
| Faster-WAM | `6bf9471c` | 32 / 16 | Proxy decoded from the one-pass cache |
| Long-WAM IDM | `eca27101` | 32 / 10 | Proxy extrapolated from noisy latents with four history latents |

The [fresh-panel seed](../../scripts/e6_geometry/capture.py) is `600000 + 6000 × task + 1000 × slot`, with task 0–9 and slot 0–2. All policies and both appearances use the same assignment. The stored action and video seeds increase by one per plan and start one higher for LingBot-VA. We pool across pathways for the **execution reader**. A pooled forecast comparison mixes direct predictions and diagnostic proxies. See the per-policy and per-appearance [counts](TABLES.md#policy-and-benchmark).

## What the reader sees

The benchmark task ID selects one or two of [17 visual questions](../../scripts/e6_geometry/questions.json). The two soup and cream-cheese questions recur across tasks. In the stove task with two pots, both pot predicates must hold for one positive pot answer. The power switch remains its own question. There are 19 task-specific requirements across ten tasks.

The single-image readers see the upright front view at the requested instant. The history model also sees its difference from the view four commands earlier. It never gets the adjacent member of the T−1 and T comparison, an episode index, the command number, the stop reason, robot state, a mask from the simulator or another model's answer. The matched input is 128 × 128 RGB after bicubic resize. The higher-resolution comparison uses 224 × 224, which cannot add detail to a smaller source frame.

* **Ending clock.** Score T−4 through T, where T is the final recorded step. On success, the complete task first becomes true at T. On timeout all five are negative. Count a duplicate scheduled image only once after checking that the decoded inputs agree.
* **Planning clock.** Take each available +8 image of a saved chunk. For a two-image reader use +4 and +8 of that same stream. A measured image must never replace a missing forecast. Chunks too short for this comparison do not supply a +8 observation.
* **Measured and reconstructed.** The execution camera and its video-codec round trip refer to the same physical instant. The simulator supplies the reference answer for both. A reconstruction can conceal a relevant detail.
* **Forecast.** Compare the answer at +8 to the execution at +8. A correct reading of a different imagined outcome can disagree with execution. These rows measure correspondence. They cannot establish what a generated image depicts.

The five policies use their [native clocks and image paths](../e6_goal_readers/METHODS.md). FastWAM uses Optional IDM. Faster-WAM's one-pass cache and Long-WAM IDM's extrapolated latents yield diagnostic decodes. Those are proxies for model state. They should be distinguished from a directly generated video. The number of available windows varies across tasks, policies and episode lengths.

## How physical labels were reconstructed

We reconstructed each execution with the matching reset seed, benchmark and scene. A first attempt to reuse the same environment across seeds moved fixed fixtures by as much as about 18 mm. We rejected that extraction and rebuilt the scene per task, variant and seed before fitting. The state vector alone does not determine every placement in the scene.

[The measurement clock](../e6_goal_readers/measurement_clock.py) restores positions for the cached transform and contact queries while keeping the integrated joint state for direct joint comparisons. This reproduces the timing used by the pinned MuJoCo and LIBERO code. We check every selected object position to within 10⁻⁶ m. We also require exact agreement among recorded predicates, restored simulator calls and the [explicit task conditions](../e6_goal_readers/supervisor_inputs.py).

The [training targets](../../scripts/e6_geometry/targets.py) record signed distances from the relevant x, y, height, radial, drawer, door or switch limits. Positive values are inside the intended boundary. The physical replay preserves strict and inclusive inequalities. Contact is encoded separately as a signed binary value. The two-pot question uses the tightest margin for each constraint. Inapplicable values are missing. We divide by the fixed channel scales, apply inverse hyperbolic sine and clip to ±3. Errors in physical units use the same clipped range for targets and estimates. Spatial units are millimeters. Joints use 1,000 times the native coordinate. Contact error is the fraction of wrong signs.

For each question we project an envelope around the object and, when applicable, its destination. The projection uses the recorded front camera. The envelope is clipped to the image. A zero-area projection contributes no center target. Geometry can be occluded, so these are projected centers and do not imply visibility. At inference only learned heatmaps predict the centers. Object error is the mean absolute error of the horizontal and vertical coordinates, in pixels on a 128-pixel grid. We compare with a fixed training median per question and with the same architecture trained without either auxiliary loss.


## Reader training

The fitting panel has 44,152 unique query positions and 84,770 question instances. The visual input can recur across neighboring positions. Model fitting uses execution images only. We hash the actual decoded inputs at both resolutions and check the earlier fit-image bank for exact copies. This rules out exact repeats within those checks. It cannot prove the absence of related scenes in pretraining.

### Qwen reproduction

**The comparison reproduces the default single-image training recipe.** The [original experiment](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/blob/65ec3e28aedaf8f0347f5ba6017b25c2ca7c8ea7/experiment_results/e6_goal_reader_v3/README.md) reports 104/416 exact transitions for its seed 0, using FastWAM and LingBot-VA on a different split. Our counts use our own recordings, end times and all five policies. We tested our own unadapted Qwen base and three training seeds. We did not reproduce the separate latent probe, codec training or two-frame Qwen ablations. A comparison between 104/416 and 49/260 cannot isolate a reader effect. For that comparison use the readers evaluated on the same 260 successes in [the fresh panel](TABLES.md#fresh-starts).

We used the pinned [gr3 source](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/tree/65ec3e28aedaf8f0347f5ba6017b25c2ca7c8ea7/scripts/gr3), its question wording, hard-negative sampler, augmentation, two-logit loss and training function. The new [data adapter](../../scripts/e6_geometry/hardq.py) gives it our shared images and complete predicate histories. A negative is hard when its next positive change occurs one to five simulator commands later. There were 5,366 such cases. Each batch draws one question and contains two positives, one hard negative and one other negative. The sampler weights eligible wordings equally. The separate question “Is the stove on?” in task 8 has only positives in training. It remains in scoring even though only 16 of the 17 questions have all three pools. [Pool counts](numbers/question_support.json)

The base is [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203). The upstream preprocessor resizes to 448 × 448. The update is rank-8 LoRA on language attention and MLP projections, with AdamW at 2 × 10⁻⁵, four microbatches of four and 1,500 optimizer steps. Each fit samples 24,000 question instances with replacement. The score is the Yes logit minus the No logit. We used the single-frame hardq arm, with no codec augmentation or later temporal decoding. This is an independent retraining on our data. The original trained adapters were unavailable. Differences from PR 56 can reflect the panel, observation frequency and image preprocessing.

Seed 0 supplies the all-stream comparison. To check sensitivity to training randomness, we repeat the same recipe with seeds 1 and 2 and score all three, their mean and the untuned base on identical batches of eight from the last five real frames. The main shuffled run uses batches of 12. The separate replay quantifies how many calls change solely from re-batching seed 0. The two extra seeds do not contribute to calibration or the forecast results.

The training receipts record two file hashes for our data adapter. We formatted it and removed an unused import between seed 0 and the repeats. We compared Python syntax trees for the image class, case builder, training loop, evaluator and main function across both files. All five matched. The upstream data, training and reader files have the same byte hashes for all seeds.

After `bootstrap.sh sources`, check the upstream training and scoring files against the recorded hashes. Run from this repository's root in an environment with NumPy installed.

```bash
python -I experiment_results/e6_geometry/verify.py --gr3 "$E6_DIR/gr3"
```

The optional check compares the upstream reader, sampler, question builder, metric functions and E6 paired counter with the receipts from all three seeds and all three evaluation panels. It reads the files as bytes. It requires no neural libraries, trained adapters or benchmark data.

### Smaller readers

The [CNN](../../scripts/e6_geometry/reader.py) starts from the earlier v23 backbone except for the cold controls. A shared image encoder predicts question scores. The spatial arm predicts a 16 × 16 heatmap each for the object and destination, then samples a 40 × 40 patch around their predicted midpoint. The physical arm adds a per-question regression head. The direct control uses the smallest required predicted margin as its sole decision score. These visual predictions have no access to the replayed measurements at inference.

Training uses seeds 20261220, 20261221 and 20261222 with 2,000 updates of 96 images per fit. The [training code](../../scripts/e6_geometry/learn.py) uses AdamW, peak learning rate 0.0006, warmup, cosine decay and averaged parameters. In each regular batch, 24 successful endings are paired with the previous 24 observations, 12 timeouts are sampled, 12 images come from T−4 through T−2 and 24 from the planning clock. Neighboring examples share color and affine augmentation. Binary losses on individual requirements and the minimum score use weights 0.6 and 0.4. Physical regression uses weighted smooth L1 (0.5) and spatial supervision uses a heatmap divergence (0.12). The ordering term has weight 0.35 and encourages a score increase across successful pairs. It enters only during training.

| Group | Designs | What changes |
| --- | ---: | --- |
| `matched` | 7 | RGB, physical, spatial, both, both with ordering, ordering plus history and the history RGB control |
| `noaux` | 2 | Keep the joint and history architectures and set both auxiliary loss weights to zero |
| `cold` | 3 | Initialize RGB, both and history from scratch |
| `rule` | 2 | Decide from predicted constraints with and without history |
| `schedule` | 3 | Sample 75% of each batch on the planning clock for RGB, both and direct |
| `large` | 2 | Use 224-pixel images for RGB and ordering |

The 19 designs give 57 fits. For each design we average the three seeds' scores per question. The combined reader then averages three designs equally, namely both, ordering and history. Its nine networks give it more capacity. The primary comparison is the single-frame joint design against matched RGB. The comparison to `noaux_both` isolates the auxiliary objectives within the same architecture. A multi-network win alone would not identify the useful ingredient.

The [historical four-image vote](../../scripts/e6_geometry/legacy.py) fixes the opening, T−8 and T−4 images for both terminal decisions. The earlier single-image v23 reader is a different reference. We show both separately. The historical vote lacks a defined full-episode clock.


## Counts and decision rules

At zero, all required scores must be strictly positive. The main metric counts no at T−1 followed by yes at T, divided by successful executions. Both no means late, both yes means premature and yes followed by no means reversed. We also count final positives on timeouts, any positive before the end, the first observed yes exactly at T, and whether the score increased. Ranking a pair correctly does not necessarily put a fixed cutoff between the two scores. First alarms are checked only at saved times.

We separately fit a single cutoff per reader using development data. Maximize exact pairs, break ties by fewer earlier alarms, then fewer timeout false positives, then distance to zero. The ending reject rule widens a band around that cutoff until at most 2% of development negatives trigger and at most 5% of development positives are dismissed. Negatives include both T−1 of successes and the last frame of timeouts. A separate rule for scheduled requirements takes the stricter per-question limits across execution and reconstruction. A missing class in development disables the corresponding selective decision. Any deferred requirement defers a whole scheduled decision. Report positive and negative coverage separately. High accuracy on a handful of answered examples is not adequate coverage.

The diagnostic floors require 80% coverage of each class, 85% balanced accuracy among answered examples, at most 2% false positives among answered negatives, at least 50 answered negatives and at least one answered positive. There is little independent support for individual questions. We report a screen as sparse when support is insufficient. For a joint screen both the camera and its reconstruction must pass. There are 190 task-requirement × policy × appearance cells. A separate view pools the same question wording. We check which questions clear the screen on all three panels and how often the reader is correct on actual changes. None of these diagnostics certify generated pixels.

The copy comparison takes the **true simulator answer at the start of each window**. It is an optimistic reference for persistence. Compare its +8 performance both overall and when the answer changed. A second comparison fixes a cutoff per reader that limits development false positives on scheduled negatives to 1% on each measured stream.

### Uncertainty

For each contrast, resample physical starts with replacement within each task, retaining both appearances, all five policies and both readers together. Compute the difference in pooled rates for each of 10,000 paired draws, using seed 20122026. Report percentile intervals. A draw with zero denominator contributes no estimate for that outcome. The paired files report usable draws. These are pointwise descriptive intervals conditional on the ten tasks and fitted readers. They do not adjust for multiple comparisons, sample new tasks or turn repeated frames, policies or training seeds into independent trials. Fresh results have three independent starting states per task.

### Comparing the two scene appearances

In an exploratory paired analysis, we matched ordinary LIBERO-10 and LIBERO-Plus by policy, physical start, task, slot and seed. We retained every pair in the success table. We counted exact transitions for the two appearances on the subset in which both episodes succeeded. The percentages therefore condition on the same set of successful pairs. Their paths and ending times can differ. The contrast is Plus minus ordinary, with the same 10,000 within-task start resamples as above. The task distribution here includes all ten tasks, even when some starts contribute no paired success.

The [appearance tables](numbers/appearance.json) use ordinary execution as the row and Plus as the column, with false before true. In the success table true means the policy completed the episode. In the exact table true means the reader got both decisions right. Each anonymous block stores the number of common successes and the net changes in exact counts, pooled over the five policies. The following command uses the original private records and published zero rules.

```bash
python -B experiment_results/e6_geometry/appearance.py --manifest "$E6_DIR/manifest" \
  --scores "$E6_DIR/scores" --models "$E6_DIR/models" --out "$E6_DIR/appearance.json"
```

A separate [fixed-state check](paired_views/README.md) holds the recorded poses fixed while changing the way the scene is rendered. Both analyses were motivated by the ordinary and Plus rates seen after the original evaluation. They do not change the primary comparison.

### Limits on changing a cutoff

This is a post hoc diagnostic on unchanged, previously scored observations. Let **a** be the smallest required question score at T−1 and **b** the corresponding minimum at T. An exact transition at cutoff **c** requires **a ≤ c < b**. A pair with a flat or falling score supplies no such interval. For the stricter first-alarm check we replace **a** with the largest whole-task score across *all* saved earlier execution observations for that attempt.

We computed the largest number of success intervals that can overlap at a single value. A maximum occurs at a left endpoint, so counting how many intervals contain each left endpoint gives an attainable count. Independently we sorted intervals by their left endpoint and placed each on the earliest ending available chain of disjoint intervals. No cutoff can hit two intervals in one chain. The number of chains therefore gives an upper bound. Both calculations agreed in every case. We also summed the separate maxima within the ten tasks. The [saved histograms](numbers/cutoff_bounds.json) give the number of chains of each length for the shared cutoff. These counts can be checked against total rises, but independent reconstruction of the overlaps requires the private scores.

These counts describe an optimistic limit for a fixed scalar score on the observed successes. They ignore timeout errors and use the full outcomes in hindsight. We did not retain or apply a new cutoff. The limit does not cover a change to the underlying model, calibration of individual requirements before taking the minimum, or a decision rule that uses additional observations.

The plot of precision under three sampling rules is another descriptive check. It uses the original zero-cutoff matrices for every +8 window, the last available +8 window and the final frame T. The last two groups use knowledge of episode length. They overlap the first group when clocks coincide.

### Portable reader checks

The [packaged readers](../../scripts/e6_geometry/README.md#compare-another-reader-privately) received 2,500 randomly ordered requests from the last five images of each of the 500 held attempts. The key linking requests to time, policy, appearance and correct answers was kept separate. Each request contained the task, its active questions, and the current and four-command-earlier observations. The combined reader used both views in batches of up to 64 requests. The Qwen reader took only the current view and processed one request at a time. Both ran on the A100. We also ran the combined reader on a CPU in float32 with Python 3.13.1, PyTorch 2.6.0, NumPy 2.3.5 and Pillow 11.1.0. Agreement of binary answers allows differences in raw margins.

Each [cross-tab](numbers/kit.json) has the original binary event as its row and the portable result as its column, in false, true order. The events are a positive answer to a required question, a positive whole-task call, an exact pair on success and a positive ending on timeout. The GPU Qwen replay with one request per forward pass is separate from the three-fit batches of eight and the primary batches of twelve. The same number of changed calls in two checks need not involve the same images.

To recompute these post hoc diagnostics with the original private archives, use the [study setup](../../scripts/e6_geometry/README.md). Save the combined GPU, combined CPU and hardq GPU replies as `combined.jsonl`, `cpu.jsonl` and `hardq.jsonl` alongside the private key and query ZIP. From the repository root, with Python 3.11 or newer, NumPy and Pillow, run

```bash
release=experiment_results/e6_geometry
python -B "$release/check_kit.py" --blind "$E6_DIR/blind" --scores "$E6_DIR/scores" \
  --models "$E6_DIR/models" --out "$E6_DIR/kit.json"
python -B "$release/cutoff_bounds.py" --scores "$E6_DIR/scores" --models "$E6_DIR/models" \
  --out "$E6_DIR/cutoff_bounds.json"
cmp "$E6_DIR/kit.json" "$release/numbers/kit.json"
cmp "$E6_DIR/cutoff_bounds.json" "$release/numbers/cutoff_bounds.json"
```

These commands require the exact original scores and manifests. For a new fit, use the matching summaries, model lock and reader outputs in a separate workspace. The public verifier can check the aggregate accounting alone.

### Rebuilding the analysis

The [CPU replay](rebuild.py) takes the original private records. It re-creates the question pools, development lock, three sets of metrics, two Qwen repeat comparisons, portable-reader cross-tabs and cutoff bounds. The 93 files exclude inference on new images, simulation and retraining. To repeat the check after restoring the archives, install the reader dependencies, keep the release checkout clean and use an empty output directory outside the repository. Set `E6_DIR` to the restored study directory with the model and score folders described above. Use a separate location for the report.

```bash
python -B experiment_results/e6_geometry/rebuild.py \
  --manifest "$E6_DIR/manifest" --geometry "$E6_DIR/geometry" --scores "$E6_DIR/scores" \
  --models "$E6_DIR/models" --gr3 "$E6_DIR/gr3" --blind "$E6_DIR/blind" \
  --out "$E6_DIR/recomputed" --report "$E6_DIR/recheck.json"
```

We checked all 2,100 capture receipts and reconstructed the 5,000 images in the private blind comparison from the archived execution cameras. The largest absolute channel difference was zero. The [host check](numbers/host_check.json) reports both the pixel comparison and the two analysis rebuilds. The latter used the original committed lock for scoring. The Windows CPU recalculation of the lock changed one numeric training median by one floating-point step. The file hashes therefore differ. The three physical-error tables had 47, 65 and 65 changed absolute sums on development, prior and fresh starts. The largest relative difference was 6.28 × 10⁻¹⁶. We report all changes. The diagnostic tolerance of 10⁻¹⁴ on positive error sums and one floating-point step on reference medians was set after observing that discrepancy. All other entries, including weights by digest and calibration decisions, must match. The Linux rebuild reproduced every file exactly.

### Files and interpretation

All matrices in `numbers/<split>/<reader>.json` use true no and yes as rows and defer, no and yes as columns. The `pair` matrix instead uses the previous call as row and the ending call as column, both ordered defer, no and yes. The two-by-two historical and physical-boundary tables omit deferral. A zero-threshold exact count is `pair[1][2]` in the three-way table. A scheduled forecast matrix uses execution as reference. The `legacy.json` timeout count called `any_timeout` includes the last two observations.

| File for each panel | Contents |
| --- | --- |
| `summary.json` | Counts, ranking and coverage inputs for all readers |
| `<reader>.json` | Outcomes, timing, support and comparisons on changed and unchanged requirements |
| `pr56.json` | Independent upstream metric replay without individual records |
| `paired.json` | Anonymous groups of ten attempts per start and the paired differences |
| `auxiliary.json` and `localization.json` | Error sums, denominators, positional accuracy and crossing bins |
| `requirements.json` | Outcomes per wording, including the changes since each replan |
| `repeats.json` and `serving.json` | Extra Qwen fits and single-query replay on the two held panels |

We record both the original training-source digests and the hashes of the consolidated scoring source. The consolidated scripts add the later controls, checks and portable command line. We compared the original saved development predictions with the release inference code for all 57 fitted CNNs and v23. All 58 had maximum absolute score difference zero. The independent aggregate verifier can reproduce arithmetic and check published receipts. Reproducing pixels or learning the parameters again requires [the separate study setup](../../scripts/e6_geometry/README.md).
