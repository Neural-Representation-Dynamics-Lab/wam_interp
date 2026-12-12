# E6 goal validation and motion correspondence across five models

## Decision for Praneeth

**Withhold automated goal labels and all E12 bucket rates.** No held-out episode has reliable measurements of every required fact. This is a failure of the measurement method. It does not establish that the model imagined an incorrect goal. The motion analysis is separate.

The [LingBot study](#three-seed-results) covers 207 episodes. The [five-model pilot](#five-model-motion-results) reuses 12 of those episodes and adds 48, for **255 distinct episodes** overall. Only LingBot received the full goal-labeler study. All motion comparisons are observational. They cannot tell us whether changing the forecast would change the action.

## Checking the labeler

Development used the episode with the smallest SHA-256 of its stem in each suite × base task. The remaining 41 LIBERO-Plus and 10 LIBERO-10 episodes were held out from candidate selection. These are the original seed-42 handoff captures. Earlier work already examined aggregate performance on these captures, so this is exploratory. Our selection and held-out evaluation used [the frozen scorer](validate_goals.py) at commit e037c42. No weights were updated.

The development inputs were the first and last complete end frames (real and same-stream VAE reconstruction) plus the actual stop frame if the episode ended inside a chunk. For each of Qwen2.5-VL-7B-Instruct and Qwen3-VL-8B-Instruct, we compared the original prompt at 448 px, 224 px, an explicit current-state prompt, and a side-by-side initial/current image. An upside-down control was ineligible for selection. The paired version used the first available recorded context on the left. It is a diagnostic extension to the single-image protocol. Neither model received simulator state, success, instructions or future labels. Scores are the positive answer token logit minus the largest competing answer logit. Ties count as negative.

We selected the largest minimum of the two development balanced accuracies, pooled for candidate choice only. Qwen3-VL with the original prompt won at 60.8% on real frames and 60.0% on reconstructions. The 128 px source images were enlarged. Enlarging them cannot recover hidden details.

[Held-out scores and counts](goal_results.json) cover 4,833 answer decisions. We compared the selected model to the saved frozen baseline. Both use all complete chunk ends for the paired comparison and the exact execution stop for the full goal. For the baseline, existing complete endpoint scores take precedence over duplicate scores at the stop. Only previously omitted stops use the terminal rerun. Partial stops have no matching reconstruction in the original data. The [report](goal_report.py) checks every prediction against the correct step and BDDL predicate columns. The table pools questions for diagnosis only. Intervals in the JSON resample whole episodes within each suite, conditional on the selected method.

| Suite | Labeler | Real balanced accuracy | Reconstruction balanced accuracy | Correctly recognized successes | False successes |
|---|---|---:|---:|---:|---:|
| LIBERO-10 | Qwen2.5 | 64.8% | 58.5% | 1/10 | No failures available |
| LIBERO-10 | Qwen3 | 70.2% | 55.6% | 1/10 | No failures available |
| LIBERO-Plus | Qwen2.5 | 59.2% | 54.5% | 4/30 | 0/11 |
| LIBERO-Plus | Qwen3 | 60.3% | 50.9% | 7/30 | 1/11 |

The registered gate checks **each question** in both sources. It needs balanced accuracy of at least 85% and false positives at most 2% with at least 50 negative examples. The original code flags smaller negative sets as insufficient and allows a balanced-accuracy-only pass. We report that result and separately require enough negatives before releasing labels. Check both the suite and the relevant perturbation group. For example, the white-mug-on-plate question had only 12 negative OOD frames per source. It passed the original suite check for Qwen3, but its false-positive rate remains uncertain. These counts are frames within episodes, so even 50 negatives would not guarantee 50 independent observations.

## Two more checks

* [A simple supervised image classifier](image_probe.py) used simulator labels, 32 × 32 normalized RGB features and class-balanced ridge regression. It held out whole starts including all reconstructions, fit separately by suite and question, and compared against a model using only elapsed steps. This is a separate analysis of all 69 episodes. Folds without both training classes made 8 OOD and 2 ID episodes unusable for complete goals. On the remaining 41 OOD episodes, image balanced accuracy was 78.8% real and 78.6% reconstructed, with false-positive rates around 17%. On 18 ID episodes, real balanced accuracy reached 91.0% but the clock alone reached 86.0%. Time and task progress can correlate strongly. [Probe counts](image_probe_results.json)
* [An AI review](ai_review.json) covered all 276 anonymized images on the six original blind pages. Codex saw the earlier aggregate findings and reviewed the images grouped by question, without source labels or the scoring key. It is an exploratory readability check. The reviewer answered every goal question on 32/69 executed terminal frames and got those 32 decisions right. The other 37 were unclear. Of 42 answered earlier real frames, 10 were wrongly labeled complete. On 43 answered earlier reconstructions, 10 were wrongly labeled complete. Only 34/69 forecast frames received a complete judgment. Selective abstention, occlusion and uncertain contact prevent trusting these annotations. A separate human review remains outstanding. Do not share these results or the key with blinded reviewers before annotation.

A useful next check would show the approach and contact over time, with matched controls from before and after a goal predicate changes. Include negative cases where an object is still held above the goal and cases where a closed container hides its contents. Use a separate human reviewer and score on distinct starts. The E12 question about realistic execution needs more than an endpoint image.

## Reproduction

Use the Linux measurement environment in [the cloud guide](../../docs/corr2_cloud.md), a 40 GB A100, and the 69 assembled captures with their original measures. Use only trusted capture archives. Keep the working directory outside the checkout. Run from the repository root. The terminal baseline can be regenerated with [the earlier instructions](README.md). Use the original margin file for an exact comparison.

```bash
export ORIGINAL="$HOME/kv_results/corr2"
export PILOT_ROOT="$HOME/kv_results/corr2-validation-v2"
export D="$PWD/experiment_results/lingbot_corr2_cloud"
export PYTHONPATH="$PWD/scripts:$PWD/scripts/corr2_confirm:$D"
export HF_HOME="$PILOT_ROOT/scratch/hf" TORCH_HOME="$PILOT_ROOT/scratch/torch"
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
mkdir -p "$PILOT_ROOT/scratch"
UV="$HOME/.local/bin/uv"
"$UV" venv --python 3.10.19 "$PILOT_ROOT/scratch/venv"
source "$PILOT_ROOT/scratch/venv/bin/activate"
"$UV" pip install -c scripts/cluster/corr2_cloud/measure.txt -e . torch torchvision transformers accelerate \
    huggingface-hub einops Pillow scipy numpy pytest
python "$D/terminal.py" measure "$ORIGINAL" "$PILOT_ROOT/terminal_margins.json"
for stage in q25 q3 test; do
    python "$D/validate_goals.py" "$ORIGINAL" "$PILOT_ROOT/scores" "$stage" || exit 1
done
python "$D/goal_report.py" "$ORIGINAL" "$PILOT_ROOT/scores" "$PILOT_ROOT/terminal_margins.json" "$PILOT_ROOT/goal_results.json"
python "$D/image_probe.py" "$ORIGINAL" "$PILOT_ROOT/image_probe_results.json"
```

## Three-seed results

[All 207 episode results](repeat_results.json) and [outcome changes and recording checks](audit_results.json) were computed on the server and independently reproduced from the downloaded archives. Both analyses agreed to within 1e-10. The 207 episodes cover 69 starts, with 3 seeds each.

| Study | Seed 42 | Seed 1042 | Seed 2042 | All seeds | Starts with mixed outcomes |
|---|---:|---:|---:|---:|---:|
| LIBERO-10 | 20/20 | 20/20 | 19/20 | 59/60 | 1/20 |
| Selected LIBERO-Plus | 35/49 | 38/49 | 38/49 | 111/147 | 12/49 |

Thirty of 49 variants succeeded every time and seven failed every time. The two repeat seeds disagreed on eight variants despite identical success counts. These are selected variants from earlier Fast-WAM results. Their success rate does not estimate full-suite performance.

Positive values below mean the forecast was closer to execution than a nearest-state lookup. Units are pixels at 128 px resolution. Intervals are 95% percentile intervals over 10,000 task-stratified bootstrap resamples of starts, with seeds nested within starts. The estimate averages within episodes before averaging over starts.

| Sample | Retained intervals | Retained advantage | All intervals | Excluded intervals |
|---|---:|---:|---:|---:|
| LIBERO-10 | 384/875 | +1.75 [1.44, 2.07] | −0.46 [−0.70, −0.22] | −2.29 [−2.67, −1.91] |
| Selected LIBERO-Plus | 1,693/3,500 | +2.06 [1.71, 2.41] | +0.20 [−0.19, 0.61] | −1.27 [−1.83, −0.68] |

The forecast advantage is sensitive to the tracking filter. Across all OOD intervals the forecast error was 2.00 px against tracked execution and 3.69 px against the simulator projection. On retained intervals the corresponding errors were 1.72 and 1.88 px. The discrepancy makes a claim of universal forecast fidelity unwarranted.

In the equal-weight comparison of eight common tasks, the advantage over a **single** lookup partner was 1.82 px larger OOD [1.21, 2.42] on retained intervals. Lookup error increased by 2.16 px, while forecast error itself increased by 0.34 px [0.15, 0.53]. This difference does not demonstrate closer absolute tracking OOD. The one-partner and all-other-start estimates have different reference pools.

Every seed and suite passed the aggregate tracker check. A separate sensitivity analysis removes a start from both evaluation and lookup if *any* seed failed the alignment check, lacked enough motion for that check, or missed the visible gripper bounding box. This affected 17 OOD starts and 1 ID start. Dropping tasks left with fewer than two starts retained 31 OOD and 18 ID starts. Retained-interval advantages were +2.14 and +1.81 px. The all-interval OOD estimate shifted to +0.95 [0.61, 1.30] px. The stricter selection changes the task and variant mix, so this is a sensitivity result.

We also applied the [image classifier to the new seeds](probe_repeats.json). Each fold trained exclusively on seed 42, excluding the target start's entire trajectory. Real and reconstructed OOD balanced accuracies were 80.6% and 80.5% at 1042, and 74.4% and 74.6% at 2042. No goal question met the strict release criteria on either repeat. The classifier was trainable on 41/49 OOD and 18/20 ID starts. The separate terminal reconstruction diagnostic reports padded and unpadded controls by number of repeated frames. No prediction from a partial chunk is added to the original paired gate.

## Five-model motion results

We finished the [task 0 pilot](pilot_results.json) on 13 December 2026, Malaysia time. Each row has two starts with three seeds each. We tracked the gripper at offsets 0, 4 and 8 and scored offsets 4 and 8. The table gives lookup error minus forecast error in 128 px equivalent units, averaged within each episode and then over six episodes. A positive number favors the forecast. The filter keeps intervals with at most 2 px error when tracking the **real** gripper against simulator projections. Every episode contributed some retained intervals.

| Policy | Suite | Solved | Kept intervals | Kept advantage | All advantage | Projection misses |
|---|---|---:|---:|---:|---:|---:|
| LingBot-VA | ID | 6/6 | 48/86 | +0.98 | −0.22 | 0 |
| LingBot-VA | OOD | 5/6 | 73/129 | +2.60 | +1.07 | 6 |
| Fast-WAM Optional IDM | ID | 6/6 | 83/141 | +0.96 | −0.37 | 0 |
| Fast-WAM Optional IDM | OOD | 6/6 | 123/194 | +0.85 | −0.09 | 10 |
| OpenWAM | ID | 5/6 | 129/188 | +1.78 | +0.74 | 0 |
| OpenWAM | OOD | 3/6 | 180/282 | +9.76 | +5.73 | 1 |
| Long-WAM IDM estimate | ID | 6/6 | 87/145 | +0.75 | −0.71 | 0 |
| Long-WAM IDM estimate | OOD | 6/6 | 81/143 | +0.25 | −0.87 | 0 |
| Faster-WAM estimate | ID | 6/6 | 51/81 | +0.25 | −0.89 | 0 |
| Faster-WAM estimate | OOD | 6/6 | 56/90 | +0.39 | −0.73 | 0 |

All five backends had positive retained-interval means in both suites. Across **all** intervals only OpenWAM had a positive mean on ID, and only OpenWAM and LingBot did on OOD. The two-start lookup is fragile. OpenWAM failed variant 305 on all seeds and solved 2402 on all seeds. Each variant supplies the other one's lookup. Its OOD lookup error was 8.33 px and forecast error was 2.60 px across all intervals. The large difference cannot establish a better policy or a more accurate model than the others.

All 60 captures passed the round-trip timing check. Projection misses count sampled steps where the projected point fell outside the gripper box despite at least 300 mask pixels. To exclude suspect lookup partners, we also dropped **both starts for a seed** if either had a miss or failed timing. This left four OOD episodes for LingBot, two for Fast-WAM and four for OpenWAM. Their all-interval advantages became +0.40, +0.31 and +5.55 px, respectively. The Fast-WAM sign depends on a single remaining seed. All other groups were unchanged. This diagnostic is too small for inference.

The repeats used capture revision `57515fe` and the four additional backends used `c6d5a3c`. Recomputing the pilot from the downloaded captures and saved tracks agreed with the server JSON within 1e-10. For the projection sensitivity check, group each suite's `by_episode` entries by the final seed suffix, remove a group if any entry has `projection_misses > 0` or false `align`, then average the remaining `all.advantage` values. The filter and this projection check address different measurement problems.

## Repeats and cross-model pilot

These follow-up runs are exploratory and isolated from the handoff. The two additional base seeds differ by 1,000 because each replan increments its seed. This separates repeats of the same start. Adjacent initial states in a given seed can still share some noise values. We keep the same simulator initialization indices. For LingBot, repeat all 49 selected variants and 20 ID starts. Each lookup uses another start of the same base task within the same seed. Bootstrap resampling keeps all seeds of one start together. The matched comparison first averages eligible intervals within a seed, then seeds within a start, starts within task and finally common tasks. In that comparison the counts after collapsing are starts. Intervals condition on the observed lookup pool. Report all intervals as well as filtered intervals and the excluded subset.

The new post-episode control stores a separate JPEG at the exact stop. If execution stops mid-latent, repeat the last observation up to three times to complete the VAE's four-step block. Record the padding in the check JSON. These images stay outside the original measures and should be stratified by padding if used. Any earlier filters, results and treatment of missing original terminal reconstructions are unchanged.

```bash
set -euo pipefail
export CORR2_RESULTS_ROOT="$PILOT_ROOT/repeats"
for seed in 1042 2042; do
    for group in idb ood; do bash scripts/cluster/corr2-cloud.sh repeat "$group" "$seed"; done
done
python "$D/repeat_trajectories.py" "$ORIGINAL" "$CORR2_RESULTS_ROOT" "$PILOT_ROOT/repeat_results.json" --track
# Keep the original ood-*/ and idb-?/ batch directories with their check/ and episodes/ folders.
python "$D/audit_repeats.py" "$ORIGINAL" "$CORR2_RESULTS_ROOT" "$PILOT_ROOT/audit_results.json"
python "$D/image_probe.py" "$ORIGINAL" "$PILOT_ROOT/probe_repeats.json" --repeats "$CORR2_RESULTS_ROOT"
```

The pilot uses task 0 (soup and tomato sauce). ID uses initial states 7 and 8. OOD uses the two task-0 variants in the existing handoff, 305 and 2402, initial state 0. Seeds are 42, 1042 and 2042. Use the saved LingBot data. The other four models each add 12 episodes. The pilot measures gripper motion only. Run each job serially on one GPU after the repeat jobs. Each backend must reproduce the native action under its recorded seed on the first call of an episode. OpenWAM uses a changing seed per replan in this experiment, overriding the deployment default of 42. The two extra capture paths support main trajectories only.

| Policy | What the tracker sees |
|---|---|
| LingBot-VA | Native decoded forecast from the streaming video model |
| Fast-WAM Optional IDM | Decoded, denoised video before action prediction |
| OpenWAM | Jointly generated video, inverse resized head tile |
| Faster-WAM | One-step clean estimate from the future cache pass |
| Long-WAM IDM | Last-velocity estimate extrapolated from the partial denoising endpoint. The action expert receives the noisy future at sigma 0.9. |

Track only offsets 0, 4 and 8 for every backend. Measure the error against simulator projections at 4 and 8 in 128 px equivalent units. Use the other same-task start as the sole lookup partner. Report a maximum real tracking error filter of 2 scaled pixels and an unfiltered estimate. Tracking quality, visibility, temporal compression and observation histories differ across backends. Treat the two clean estimates separately from native video. Two starts per suite cannot establish generalization. Do not pool the architectures or interpret a small advantage as an improvement in task success.

```bash
python scripts/cluster/corr2_cloud/pilot_assets.py "$PILOT_ROOT/scratch/assets"
for group in idb ood; do
    bash scripts/cluster/corr2-pilot.sh prepare "$group"
done
for model in longwam_idm openwam fastwam_idm fasterwam; do
    for group in idb ood; do
        bash scripts/cluster/corr2-pilot.sh "$model" "$group"
    done
done
python "$D/pilot.py" "$PILOT_ROOT" "$ORIGINAL" "$PILOT_ROOT/pilot_results.json" --track
# The plot can also be regenerated from the committed seed-42 results alone by dropping --repeats.
"$UV" pip install matplotlib
python "$D/plot_validation.py" "$PILOT_ROOT" --repeats "$PILOT_ROOT/repeat_results.json" --pilot "$PILOT_ROOT/pilot_results.json"
```

To regenerate both figures from the committed JSON files alone, run `python "$D/plot_validation.py" ./figures --repeats "$D/repeat_results.json" --pilot "$D/pilot_results.json"` with Matplotlib installed.

Keep the raw episodes, checks, tracker files, six review answers and model margins with the research team. Back up the data outside the rented host before retiring it. The Git checkout contains the code and aggregate reports. The model weights, checkout-specific simulator assets and large capture archives are excluded.
