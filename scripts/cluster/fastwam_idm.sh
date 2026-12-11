# Fast-WAM Optional IDM (E7's checkpoint) for the jobs that run it, staged in job scratch. Sourced from the repo copy;
# uses SCRATCH, sets CK (checkpoint dir) and W (Wan assets), and points DiffSynth at them.
#   fastwam_idm_download   checkpoint and Wan assets; run in the background while the preflight tests run
#   fastwam_idm_verify     E7's checkpoint_sha256 and dataset_stats_sha256

# Wan T5 / VAE / tokenizer: the original files from HF at the revisions longwam's BASE_ASSETS pins (ModelScope, E7's
# source, ran at 0.2-0.4 MB/s here: job 25772 spent 8623 s downloading). The capture sets model.redirect_common_files=false.
export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface DIFFSYNTH_MODEL_BASE_PATH="$SCRATCH/wan_assets" MODELSCOPE_CACHE="$SCRATCH/ms"
# Checkpoint at the pinned revision that benchmark_results/fastwam/libero_10/optional_idm_idm_bf16_published_shift
# records, whose sha256 is E7's; stalls get retried. The Wan paths are where helpers/io.py looks before downloading.
REV=8eaceeb24c3cc92ff2a9c9a9d266a4941b836705
CK="$SCRATCH/checkpoints/fastwam"
W="$SCRATCH/wan_assets"

fastwam_idm_download() {
  for i in 1 2 3 4 5; do
    timeout 1800 python -c "from huggingface_hub import snapshot_download as s
from wam_interp.models.longwam.loader import BASE_ASSETS
s('yuanty/fastwam', revision='$REV', local_dir='$CK', allow_patterns=['libero_optional_idm_2cam224.pt', 'libero_optional_idm_2cam224_dataset_stats.json'])
for repo, asset in BASE_ASSETS.items():
    s(repo, revision=asset['revision'], local_dir='$W/' + repo, allow_patterns=list(asset['files']))" && return 0
    echo "checkpoint download attempt $i failed"
  done
  return 1
}

fastwam_idm_verify() {  # E7's reports (experiment_results/fastwam_e7_normal)
  sha256sum -c - <<EOS
26b4efffded221b9a303ca8f2cddb9999c8b7524e2751c855c74a986242ce8b4  $CK/libero_optional_idm_2cam224.pt
30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638  $CK/libero_optional_idm_2cam224_dataset_stats.json
EOS
}
