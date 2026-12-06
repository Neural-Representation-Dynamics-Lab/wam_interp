#!/bin/bash
# CORR2 capture (tasks/corr2.md): Fast-WAM Optional IDM (condition idm) on LIBERO-10 with Jiwon's E7 protocol.
# corr2_capture_fw.sbatch with E7's checkpoint (yuanty/fastwam libero_optional_idm_2cam224, sha256-checked against the
# E7 reports) and the Wan T5 / VAE / tokenizer as E7's config loads them (redirect_common_files=true: DiffSynth's
# converted safetensors, from ModelScope, FastWAM's default source), all staged in /dev/shm. E7 ran in the LIBERO-Plus
# checkout; this uses upstream LIBERO, as the other CORR2 captures. Arguments: the run name, then the capture arguments
# other than model, checkpoint and output dir:
#   fq submit wam_interp corr-capture 100 ~/kv_results/corr2/idm-smoke1 scripts/cluster/corr2_capture_fastwam_idm.sbatch \
#     idm-smoke1 --tasks 0 --inits 3 --seed 42 --branch-every 2 --video-seeds 2 --action-seeds 1 --verify-branching
# GB10 (aarch64, 61 GB /dev/shm, 124 GB unified memory) as the Faster-WAM capture; L40S as the fallback.
#SBATCH -p general
#SBATCH --gres=gpu:gb10:1
##SBATCH --gres=gpu:l40s:1  # L40S fallback: use this line instead of the one above
#SBATCH -c 16
#SBATCH --mem=100G
#SBATCH -t 3:00:00
#SBATCH -J corr2
#SBATCH -o /nethome-instruction/pi34/logs/%x-%j.log

set -euo pipefail
RUN=$1; shift
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -d "$REPO/src" ] || REPO="${REPO/#\/nethome\//\/nethome-instruction\/}"
HOME_DIR="$HOME"; ls "$HOME_DIR" >/dev/null 2>&1 || HOME_DIR="${HOME/#\/nethome\//\/nethome-instruction\/}"
RESULTS="$HOME_DIR/kv_results/corr2/$RUN"
[ ! -e "$RESULTS/episodes" ] || { echo "$RESULTS already has episodes"; exit 2; }
mkdir -p "$RESULTS"
SCRATCH="/dev/shm/${USER}-corr2idm-${SLURM_JOB_ID}"; mkdir -p "$SCRATCH"
cleanup() { rm -rf "$SCRATCH"; }; trap cleanup EXIT; trap 'cleanup; exit 143' TERM INT

# Stop 10 min before the walltime so the node is not drained by a failed kill (vault Futurama README).
left() { local t=$1 d=0 a b c; case $t in *-*) d=${t%%-*}; t=${t#*-};; esac; IFS=: read -r a b c <<< "$t"
  if [ -z "$c" ]; then echo $(( 10#$d * 86400 + 10#$a * 60 + 10#$b )); else echo $(( 10#$d * 86400 + 10#$a * 3600 + 10#$b * 60 + 10#$c )); fi; }
STOP=$(( $(date +%s) + $(left "$(squeue -h -j "$SLURM_JOB_ID" -o %L)") - 600 ))

export UV_CACHE_DIR="$SCRATCH/uv" UV_PYTHON_INSTALL_DIR="$SCRATCH/py" HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/xdg"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/inductor" TRITON_CACHE_DIR="$SCRATCH/triton"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$SCRATCH/libero_config"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_DISABLE_XET=1
# Wan T5 / VAE / tokenizer from ModelScope (FastWAM's default source), as libero_eval.sbatch loads them
export DIFFSYNTH_DOWNLOAD_SOURCE=modelscope DIFFSYNTH_MODEL_BASE_PATH="$SCRATCH/wan_assets" MODELSCOPE_CACHE="$SCRATCH/ms"
# GPUs are not bound to jobs on the L40 / L40S nodes: take the least used card for CUDA and EGL.
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
export MUJOCO_EGL_DEVICE_ID=$CUDA_VISIBLE_DEVICES
UV="$HOME_DIR/.local/bin/uv"
if [ "$(uname -m)" = aarch64 ]; then  # DGX Spark (GB10): the home uv is x86_64
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$SCRATCH/uvbin" UV_NO_MODIFY_PATH=1 sh >/dev/null
  UV="$SCRATCH/uvbin/uv"
fi
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES results=$RESULTS args=$*"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv | tee "$RESULTS/nvidia-smi.csv"

cp -r "$REPO" "$SCRATCH/wam_interp" && cd "$SCRATCH/wam_interp"
find src scripts tests -name '*.py' -o -name '*.sbatch' | sort | xargs sha256sum > "$RESULTS/source_sha256.txt"

T0=$(date +%s)
"$UV" venv --python 3.10 "$SCRATCH/venv" -q && . "$SCRATCH/venv/bin/activate"
"$UV" pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
"$UV" pip install -q -e ".[fastwam,libero]" pytest Pillow h5py  # robosuite.utils.camera_utils imports h5py
git clone -q --depth 1 --no-checkout --branch master https://github.com/Lifelong-Robot-Learning/LIBERO.git "$SCRATCH/LIBERO"
git -C "$SCRATCH/LIBERO" fetch -q --depth 1 origin 8f1084e3132a39270c3a13ebe37270a43ece2a01
git -C "$SCRATCH/LIBERO" checkout -q --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
"$UV" pip install -q -e "$SCRATCH/LIBERO" --no-deps --config-settings editable_mode=compat
mkdir -p "$LIBERO_CONFIG_PATH" "$SCRATCH/libero_datasets"
LR="$SCRATCH/LIBERO/libero/libero"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $LR
bddl_files: $LR/bddl_files
init_states: $LR/init_files
datasets: $SCRATCH/libero_datasets
assets: $LR/assets
EOF
"$UV" pip freeze > "$RESULTS/pip_freeze.txt"
echo "env ready in $(( $(date +%s) - T0 ))s"

# Checkpoint (pinned revision: the one benchmark_results/fastwam/libero_10/optional_idm_idm_bf16_published_shift
# records, whose sha256 is E7's) and Wan assets (unpinned, as E7 loaded them) download while the preflight tests run;
# stalls get retried. The Wan paths and patterns are the ones helpers/io.py looks for before downloading.
REV=8eaceeb24c3cc92ff2a9c9a9d266a4941b836705
CK="$SCRATCH/checkpoints/fastwam"
W="$SCRATCH/wan_assets"
download() {
  for i in 1 2 3 4 5; do
    timeout 1800 python -c "from huggingface_hub import snapshot_download as s
from modelscope import snapshot_download as m
s('yuanty/fastwam', revision='$REV', local_dir='$CK', allow_patterns=['libero_optional_idm_2cam224.pt', 'libero_optional_idm_2cam224_dataset_stats.json'])
for repo, pattern in (('DiffSynth-Studio/Wan-Series-Converted-Safetensors', 'models_t5_umt5-xxl-enc-bf16.safetensors'),
                      ('DiffSynth-Studio/Wan-Series-Converted-Safetensors', 'Wan2.2_VAE.safetensors'),
                      ('Wan-AI/Wan2.1-T2V-1.3B', 'google/umt5-xxl/*')):
    m(repo, local_dir='$W/' + repo, allow_file_pattern=pattern)" && return 0
    echo "checkpoint download attempt $i failed"
  done
  return 1
}
download > "$SCRATCH/download.log" 2>&1 &
DL=$!

python -m pytest -q -s -p no:cacheprovider tests/test_corr_capture.py tests/test_corr_capture_fastwam.py \
  tests/test_corr_capture_libero.py tests/test_lingbot_repeat.py 2>&1 | tee "$RESULTS/preflight.txt"  # pipefail
wait "$DL" || { cat "$SCRATCH/download.log"; echo "checkpoint download failed"; exit 1; }
# E7's checkpoint_sha256 and dataset_stats_sha256 (experiment_results/fastwam_e7_normal reports)
sha256sum -c - <<EOF
26b4efffded221b9a303ca8f2cddb9999c8b7524e2751c855c74a986242ce8b4  $CK/libero_optional_idm_2cam224.pt
30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638  $CK/libero_optional_idm_2cam224_dataset_stats.json
EOF
echo "checkpoint ready in $(( $(date +%s) - T0 ))s ($(du -sh "$CK" "$W" | cut -f1 | tr '\n' ' '))"
df -h /dev/shm | tail -1

echo "starting capture at $(( $(date +%s) - T0 ))s"
timeout -k 60 $(( STOP - $(date +%s) )) python scripts/corr2_capture.py --model fastwam_idm --checkpoint "$CK" \
  --output-dir "$RESULTS" "$@"
# V4: the capture reads no LIBERO demonstration; the datasets folder LIBERO is pointed at stays empty.
[ -z "$(ls -A "$SCRATCH/libero_datasets")" ] || { echo "V4 FAIL: libero_datasets is not empty"; exit 1; }
echo "V4: libero_datasets is empty"
du -sh "$RESULTS"/* | tee "$RESULTS/sizes.txt"
echo "done in $(( $(date +%s) - T0 ))s"
