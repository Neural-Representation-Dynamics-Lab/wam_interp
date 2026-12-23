# E6 reader experiment

This directory trains and compares image readers for LIBERO-10 goal conditions. Start with [the results](../../experiment_results/e6_geometry/README.md), [the original protocol](PROTOCOL.md) and [the scoring rules](ANALYSIS.md). Each observation is scored independently. Only a history reader receives the photograph from four commands earlier. The simulator provides training targets and evaluation labels for real observations.

## Verify the aggregate release

From this checkout, use Python 3.11 with NumPy. Checking model code separately requires PyTorch and Pillow.

```bash
python -I experiment_results/e6_geometry/verify.py
python -B scripts/e6_geometry/selfcheck.py
```

The verifier checks counts, paired calculations, PR 56 agreement, file digests and the code frozen before evaluation. It cannot validate individual pixels or retrain a model from aggregate results.

## Recreate a study on Linux

Use a private persistent volume with sufficient space for five checkpoints, shared video weights, LIBERO-Plus assets, four simulator environments and the raw observations. The six model bundles alone occupy about 99 GB. We used x86-64 Linux, a 40 GB A100, a CUDA 12.8 compatible driver and offscreen EGL. Allow several days on one such GPU for a complete new collection. Install Git, Python 3, `uv`, Bash, curl, tar, bzip2, a C compiler and the NVIDIA EGL runtime. Use one GPU at a time. The environment and model revisions for this study are recorded in [numbers](../../experiment_results/e6_geometry/numbers).

Keep this checkout at the release commit. The scripts use separate pinned checkouts for the original five-policy capture and [Praneeth's PR 56](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/pull/56). No changes to those branches are needed. The commands below start at the root of this repository.

```bash
export E6_DIR=/mnt/persistent/e6-reader
export E6_GPU=0
cd scripts/e6_geometry
bash bootstrap.sh sources
bash bootstrap.sh reader
bash bootstrap.sh qwen
bash simulator.sh prepare idb
bash simulator.sh prepare ood
bash simulator.sh assets idb
```

`idb` is LIBERO. `ood` is LIBERO-Plus. The same model assets serve both. The installer pins the five-policy code at `8f5bfb66956abcdc71773f7b5ca3850d50c20cde`, the gr3 implementation at `65ec3e28aedaf8f0347f5ba6017b25c2ca7c8ea7` and Qwen3-VL-2B-Instruct at `89644892e4d85e24eaac8bacfd4f463576704203`. The two simulator installations and the reader environment must stay separate. Use the package versions in `reader-requirements.txt` for the latter.

### Collect and check observations

```bash
bash study.sh select
bash study.sh capture
bash study.sh prepare
```

Selection visits 15 physical starts per task across five panels. The prospective assignments pair the same initial states and task instructions with new visual settings. Capture includes repeated policy seeds and both appearances, giving 2,100 episodes. To run one piece of the collection after selection use, for example, `bash simulator.sh capture idb prospective fasterwam`. Collection skips complete matching attempts on restart. An existing incomplete attempt raises an error. Review its cause before retrying. A `STOP` file under `$E6_DIR/raw/<panel>/` stops the run at the next episode boundary.

The reader consumes the front camera of the native policy input. Its history source always matches the current image source. The capture retains the simulator states, measured predicates, observed camera images and predicted and reconstructed frames needed for this analysis. Only open trusted local capture files. Some arrays store JPEG bytes as NumPy objects.

The `prepare` stage checks the attempt manifest, replays physical targets, compares every sampled predicate with both the stored label and a separate rule, and checks for exact image overlap at both input sizes. For a laboratory repeat with the original image hashes, replace the last command with `bash study.sh prepare --prior /path/to/prior-hashes`. The directory contains `fit-sha.npy`, `aux-pose-sha.npy` and `aux-event-sha.npy`. These are optional for a new study.

### Optional first-case check

Use a second, empty output directory for an independent capture of task 0 at the first prospective slot in every policy and appearance. This reads the same software and assets. It is a check for replay on one machine. Across GPU families expect numerical differences. Run from `scripts/e6_geometry` after the main capture.

```bash
(
    set -euo pipefail
    original=$E6_DIR
    export E6_CAPTURE="$original/capture" E6_ASSETS="$original/assets"
    export E6_DIR="$original/recheck"
    mkdir -p "$E6_DIR"
    ln -s "$original/sim" "$E6_DIR/sim"
    for suite in idb ood; do
        bash simulator.sh select "$suite" prospective
    done
    for model in fastwam_idm openwam fasterwam longwam_idm lingbot_va; do
        for suite in idb ood; do
            bash simulator.sh capture "$suite" prospective "$model" --first-only
        done
    done
    "$original/reader/bin/python" compare_capture.py "$original/raw/prospective" \
        "$E6_DIR/raw/prospective" "$original/analysis/replay.json"
)
```

### Fit, freeze and evaluate

The original warm-start and historical comparisons use private `v06.pt`, `v23.pt` and `v24.pt` files. Their exact digests are checked before use. To repeat them, set `E6_LEGACY` to the folder containing those files before fitting and keep it set through scoring. Leave it unset to run from scratch. The latter trains the same architectures and the Qwen comparison, omits the historical readers and will produce different numbers. The `cold` arms always start from scratch. Qwen always starts from its public base. No project checkpoint or raw rollout is distributed in this PR.

```bash
set -euo pipefail
for group in matched noaux cold rule schedule large hardq hardq1 hardq2; do
    bash study.sh fit "$group"
done
bash study.sh freeze
export COMMITMENT=$(sha256sum "$E6_DIR/analysis/lock.json" | cut -d' ' -f1)
echo "$COMMITMENT"
for split in dev test prospective; do
    bash study.sh evaluate "$split"
done
for split in test prospective; do
    bash study.sh repeats "$split"
    bash study.sh serving "$split"
done
```

Retain that digest separately before scoring either held panel. The lock contains the initialization and fitted checkpoint identities, fixed comparison list, analysis file hashes, development cutoffs and assignment receipt. A new study produces its own digest. Neither sampling outcomes nor held labels can enter fitting through the CLI. Fitting refuses to replace existing model directories. Evaluate a held split once in a fresh score directory. Preserve logs and private artifacts on a persistent volume when moving machines.

The released study reused existing captures for the first 1,800 attempts. It selected a further 300 attempts before fixing the analysis and collected those after the lock. The public driver can collect all panels in advance. Its split and role checks isolate the evaluation inputs during training. The compact driver stores fewer auxiliary artifacts than the original capture jobs. Its receipts will therefore differ. The same physical assignments were checked for all 150 starts, and targets matched on 20 replays across the two suites. We did not regenerate the full historical archive from a clean machine as a second independent study.

### Run the fitted readers on your own images

Use upright front-camera RGB for one of the ten original tasks. Supply the original task ID, including for its Plus variants. A forecast at +8 uses earlier and current frames from **the same forecast** at +4 and +8. The Qwen reader uses only the current frame. Neither script accepts a success label, execution outcome, current state vector or length of the episode.

```bash
PY="$E6_DIR/reader/bin/python"
args=(--models "$E6_DIR/models" --lock "$E6_DIR/analysis/lock.json"
      --commitment "$COMMITMENT" --task 0 --current /data/front-plus8.png)
"$PY" predict.py "${args[@]}" --earlier /data/front-plus4.png --device cuda
HF_HUB_OFFLINE=1 PYTHONPATH="$E6_DIR/gr3/scripts" \
    "$PY" predict_qwen.py "${args[@]}" --base "$E6_DIR/qwen"
```

`predict.py` also supports `--device cpu` in float32. Batching and precision can change logits close to a cutoff. `questions.json` gives the question text in head order. `raw_completion` uses the zero cutoff. `transition_screen` applies a single reject band calibrated for endings. `scheduled_requirements` and `scheduled_screen` use the separate +8 calibration. A deferred question defers the full scheduled call. These are estimates for research. The scripts explicitly mark imagined labels as unvalidated.

To take the fitted readers to another host, use the following command from the same directory. The ZIP contains the nine committee weights, the seed 0 Qwen adapter, upstream inference source, the lock, application scripts and checksums. It excludes the Qwen base and all captures. Keep the ZIP private.

```bash
"$PY" package_readers.py --models "$E6_DIR/models" --lock "$E6_DIR/analysis/lock.json" \
    --commitment "$COMMITMENT" --gr3 "$E6_DIR/gr3" --out "$E6_DIR/reader-kit.zip"
```

### Compare another reader privately

The optional blind panel contains the last five observations of every held attempt, each with its own t−4 context. It includes both successes and timeouts. The requests carry task and question IDs. They omit the outcome, execution step, policy, suite, pairing and order. The distribution is concentrated near the end of an episode, so this panel measures timing at the end. It cannot measure false alarms over a complete run.

```bash
blind="$E6_DIR/blind"
"$PY" blind_panel.py export --manifest "$E6_DIR/manifest" --geometry "$E6_DIR/geometry" \
    --lock "$E6_DIR/analysis/lock.json" --commitment "$COMMITMENT" --out "$blind"
"$PY" blind_panel.py run --queries "$blind/queries.zip" --models "$E6_DIR/models" \
    --lock "$E6_DIR/analysis/lock.json" --commitment "$COMMITMENT" --device cuda \
    --out "$blind/reader.jsonl"
"$PY" blind_panel.py grade --queries "$blind/queries.zip" --key "$blind/private-key.json" \
    --predictions "$blind/reader.jsonl" --out "$blind/aggregate.json"
```

For Qwen add `--reader hardq --base "$E6_DIR/qwen"` to `run` and place `$E6_DIR/gr3/scripts` on `PYTHONPATH`. Keep the key separate. A new reader should see only `queries.zip`, return one JSON object per line with `id` and `margins` in the listed question order, and use positive values for yes. Missing, duplicate and non-finite answers fail the check. The grader uses no/yes order on both axes. It never treats two positive answers as an exact transition.

### Where to look

| Location | Contents |
| --- | --- |
| `$E6_DIR/raw` | Selected states, checkpoint runs and capture receipts |
| `$E6_DIR/manifest` and `geometry` | Private index and simulator targets |
| `$E6_DIR/models` | Model weights and training receipts |
| `$E6_DIR/scores` | Private aligned predictions and replay receipts |
| `$E6_DIR/analysis` | Audits, commitment, aggregate tables and comparisons |

The aggregate verifier targets the fixed release. For another study, preserve the corresponding receipt and inspect its own support and inclusion checks. Do not overwrite the published figures or apply the published model lock to a refit.
