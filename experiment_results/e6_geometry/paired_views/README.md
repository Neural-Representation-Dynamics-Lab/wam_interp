# What changes when we render the same ending twice?

**We kept the robot and objects in their recorded positions.** The paired policy comparison uses two separate executions in different scenes. It lets the policy move differently. Here we render each of those executions in *both* appearances. This isolates a reader's sensitivity to how a recorded scene looks. It cannot tell us what the policy would have done in a different scene.

This was an exploratory follow-up after we had seen the original scores. It uses the frozen readers and the zero cutoff. We made no changes to the main analysis.

## Did the rendering controls pass?

Yes. We used all 300 attempts, including 40 timeouts. Each supplies T−1 and T and their four-command histories, T−5 and T−4. Both scenes used the same recorded joint coordinates. This gives 1,200 underlying observations and 2,400 rendered images. The reader takes each terminal decision separately. The combined reader sees the context. The single-frame hardq reader does not.

* All 300 attempts reproduced the recorded predicates for all four observed times in both appearances. The maximum object-position discrepancy from the archived measurements was below 6 × 10⁻⁸ m. The gripper and tracked object coordinates used for the two rendered appearances agreed exactly.
* All 1,200 native images had mean absolute channel error below one 8-bit level relative to the archived inputs. The mean across images was 0.064 and the largest image mean was 0.550. Only 35 images were identical byte for byte after decoding. The mean absolute error between appearances was 35.53 levels. The appearance changed all 1,200 images. These numbers describe pixel averages. They do not bound each pixel.
* The approximate camera pose had mean maximum gripper-coordinate error 1.99 µm compared with the recorded sensor. Its maximum was 60.2 µm. The [sensor timing check](CLOCK.md) explains the distinction between restoring observations and verifying labels.
* Running forward dynamics immediately on the saved state changed six of the 1,200 predicate answers at T−1 and T. This would have turned six recorded no/yes pairs into yes/yes, leaving 254/260 exact and no positive ending on 40 timeouts. We kept the online labels. This is a check on the timing of these recordings only. It cannot diagnose another study's labels.

## Did the readers change their calls?

The combined reader and the retrained Qwen seed 0 each reproduced all 1,140 archived question decisions from their separate [portable checks](../numbers/kit.json) at T−1 and T. We used the combined reader on CPU and served Qwen one request at a time on GPU. The latter setting gives 51 exact pairs over the original 260 successes. The batched 49/260 remains the main Qwen result.

| Source of trajectory | Reader | Archived exact | Ordinary render | Plus render | Plus minus ordinary in points [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary | Combined | 95/147 | 86/147 | 62/147 | −16.3 [−25.2, −8.1] |
| Plus | Combined | 51/113 | 61/113 | 50/113 | −9.7 [−15.8, −3.9] |
| Ordinary | Qwen | 31/147 | 24/147 | 30/147 | +4.1 [−4.8, +12.9] |
| Plus | Qwen | 20/113 | 26/113 | 16/113 | −8.8 [−15.2, −2.8] |

On ordinary trajectories the combined reader lost 31 exact calls and gained seven under the Plus appearance. On Plus trajectories it lost 15 and gained four. This pattern occurred with the same recorded motion in each comparison. The Qwen results differed in direction across trajectory sources. One interval included zero.

**Native replay also affected the decisions.** Changing from the archived images to the native render changed 34/600 whole-task answers for the combined reader and 85/600 for Qwen. The exact status changed on 16/260 successes for the combined reader (13 lost, three gained) and 21/260 for Qwen (16 lost, five gained). This is why we compare two re-renders side by side and report the original images separately. Small mean pixel differences do not guarantee the same decision.

Across all 40 timeout endings, the combined reader gave five false positives on ordinary renders and five on Plus renders. Qwen gave nine and six. These counts combine the three timeouts from ordinary executions and 37 from Plus. The [appendix](../TABLES.md#holding-the-recorded-state-fixed) separates them and breaks down successes by camera, lighting and background. The same physical starts contribute to both trajectory sources. They do not give two independent replications.

![Exact transitions under ordinary and Plus appearances, with intervals by source](../figures/views.png)

## Recompute the comparison

The [design](DESIGN.md) describes what we decided before generating the full set of renders. The [clock note](CLOCK.md) explains a small sensor alignment check. This is a supplement to the frozen study. It requires the exact trusted recording archives, model files, blind scores and manifest for that study. Their paths can change. A fresh fit or a new collection will have a different identity and will fail the digest checks here.

Use the [pinned capture, simulator and reader environments](../../../scripts/e6_geometry/README.md) and the [portable comparison files](../METHODS.md#portable-reader-checks). Use the full recording files, including `observed.npz`, the metadata, receipts, simulator state vectors and camera calibration. Store the restored roots in `$E6_DIR/manifest/roots.json`. The blinded GPU replies must be named `combined.jsonl` and `hardq.jsonl` beside the evaluator's `private-key.json`. Do not distribute that folder. Only the final summary is aggregate.

From the repository root in Bash, run

```bash
set -euo pipefail
umask 077
: "${E6_DIR:?Choose a private directory outside the repo}"
job=experiment_results/e6_geometry/paired_views
PY="$E6_DIR/reader/bin/python"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$E6_DIR/gr3/scripts"
export CUDA_VISIBLE_DEVICES="${E6_GPU:-0}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Run each render in its own benchmark environment. No policy is loaded.
bash "$job/render.sh" idb
bash "$job/render.sh" ood
work="$E6_DIR/view-scores"
mkdir -p "$work"
args=(--manifest "$E6_DIR/manifest" --frames "$E6_DIR/paired-views")
"$PY" -B "$job/score.py" "${args[@]}" --reader combined --device cpu \
    --models "$E6_DIR/models" --out "$work/combined.npz"
"$PY" -B "$job/score.py" "${args[@]}" --reader hardq --device cuda \
    --models "$E6_DIR/models" --base "$E6_DIR/qwen" --out "$work/hardq.npz"
"$PY" -B "$job/summarize.py" "${args[@]}" --scores "$work" \
    --blind "$E6_DIR/blind" --out "$E6_DIR/views.json"
cmp "$E6_DIR/views.json" experiment_results/e6_geometry/numbers/views.json
```

A first try can add `--first` to both rendering calls for task 0, slot 0 across both trajectory sources and five policies. Run both full calls to finish before scoring. Render files from a different script revision or capture fail the receipt check. Scoring refuses to overwrite existing responses. A byte match of the last file is a same-input reproducibility check. Changes in GPU, driver, renderer or score precision can affect it.

## Reading the files

The [JSON](../numbers/views.json) separates `idb` (ordinary trajectories) and `ood` (Plus trajectories). For each original trajectory, `archived_pair` uses its original camera inputs. The other two pair tables use identical recorded poses rendered in each scene. Each table uses T−1 as row and T as column, ordered no then yes. The upper-right count is exact. The `exact` and `timeout` comparison matrices put ordinary appearance in rows and Plus in columns. For a successful attempt the event is getting both calls right. For a timeout it is an incorrect yes at T. The native check compares the archived image and its re-render in the original scene in that order.

Intervals resample three physical starts with replacement within each of the ten tasks, keeping the five policies together. The paired difference uses the pooled successes in each draw. The stored blocks give the denominator and the net change per start in task order. Zero-denominator draws do not enter the percentiles. These pointwise intervals condition on these readers and tasks. More detail appears in the [numerical appendix](../TABLES.md#holding-the-recorded-state-fixed).
