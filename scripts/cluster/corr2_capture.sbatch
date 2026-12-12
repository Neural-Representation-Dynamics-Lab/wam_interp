#!/bin/bash
# CORR2 capture (tasks/corr2.md): LingBot-VA on LIBERO-10. Builds the env, runs the capture tests (including the
# LIBERO preflight), stages the checkpoint in /dev/shm and runs scripts/corr2_capture.py. Results go to
# $HOME/kv_results/corr2/<run>. Arguments: the run name, then the capture arguments other than model, checkpoint
# and output dir:
#   fq submit wam_interp corr-capture 100 ~/kv_results/corr2/smoke1 scripts/cluster/corr2_capture.sbatch smoke1 \
#     --tasks 0 --inits 0 --seed 42 --branch-every 1 --video-seeds 4 --action-seeds 2 --verify-branching
# --variants <ids> instead of --tasks runs LIBERO-Plus libero_10 variants (OOD) in the pinned LIBERO-Plus checkout with
# its assets and ImageMagick, all in job scratch.
#SBATCH -p general
#SBATCH --gres=gpu:gb10:1
#SBATCH -c 16
#SBATCH --mem=100G
#SBATCH -t 3:00:00
#SBATCH -J corr2

set -euo pipefail
RUN=$1; shift
case " $* " in *" --variants "*) PLUS=1;; *) PLUS=0;; esac
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -d "$REPO/src" ] || REPO="${REPO/#\/nethome\//\/nethome-instruction\/}"
HOME_DIR="$HOME"; ls "$HOME_DIR" >/dev/null 2>&1 || HOME_DIR="${HOME/#\/nethome\//\/nethome-instruction\/}"
RESULTS="${CORR2_CLOUD_OUTPUT:-$HOME_DIR/kv_results/corr2/$RUN}"
[ ! -e "$RESULTS/episodes" ] || { echo "$RESULTS already has episodes"; exit 2; }
mkdir -p "$RESULTS"
SCRATCH="${CORR2_CLOUD_SCRATCH:-/dev/shm/${USER}-corr2-${SLURM_JOB_ID:-local}}"; mkdir -p "$SCRATCH"
if [ -z "${CORR2_CLOUD_SCRATCH:-}" ]; then
  cleanup() { rm -rf "$SCRATCH"; }; trap cleanup EXIT; trap 'cleanup; exit 143' TERM INT
fi

# Stop 10 min before the walltime so the node is not drained by a failed kill (vault Futurama README).
left() { local t=$1 d=0 a b c; case $t in *-*) d=${t%%-*}; t=${t#*-};; esac; IFS=: read -r a b c <<< "$t"
  if [ -z "$c" ]; then echo $(( 10#$d * 86400 + 10#$a * 60 + 10#$b )); else echo $(( 10#$d * 86400 + 10#$a * 3600 + 10#$b * 60 + 10#$c )); fi; }
if [ -n "${CORR2_CLOUD_STOP:-}" ]; then STOP=$CORR2_CLOUD_STOP; else
  STOP=$(( $(date +%s) + $(left "$(squeue -h -j "$SLURM_JOB_ID" -o %L)") - 600 ))
fi

export UV_CACHE_DIR="$SCRATCH/uv" UV_PYTHON_INSTALL_DIR="$SCRATCH/py" HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/xdg"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/inductor" TRITON_CACHE_DIR="$SCRATCH/triton"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$SCRATCH/libero_config"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_DISABLE_XET=1
# GPUs are not bound to jobs on the L40 / L40S nodes: take the least used card for CUDA and EGL.
export CUDA_VISIBLE_DEVICES="${CORR2_CLOUD_GPU:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)}"
export MUJOCO_EGL_DEVICE_ID=$CUDA_VISIBLE_DEVICES
UV="${CORR2_CLOUD_UV:-$HOME_DIR/.local/bin/uv}"
if [ "$(uname -m)" = aarch64 ]; then  # DGX Spark (GB10): the home uv is x86_64
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$SCRATCH/uvbin" UV_NO_MODIFY_PATH=1 sh >/dev/null
  UV="$SCRATCH/uvbin/uv"
fi
echo "host=$(hostname) job=${SLURM_JOB_ID:-$RUN} gpu=$CUDA_VISIBLE_DEVICES results=$RESULTS args=$*"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv | tee "$RESULTS/nvidia-smi.csv"

if [ -n "${CORR2_CLOUD_SCRATCH:-}" ]; then
  mkdir "$SCRATCH/wam_interp"
  git -C "$REPO" archive HEAD | tar -x -C "$SCRATCH/wam_interp"
else
  cp -r "$REPO" "$SCRATCH/wam_interp"
fi
cd "$SCRATCH/wam_interp"
if [ -n "${CORR2_CLOUD_SCRATCH:-}" ]; then . scripts/cluster/corr2_cloud/egl.sh; fi
find src scripts tests -name '*.py' -o -name '*.sbatch' -o -name '*.sh' | sort | xargs sha256sum > "$RESULTS/source_sha256.txt"

T0=$(date +%s)
"$UV" venv --python "${CORR2_CLOUD_PYTHON:-3.10}" "$SCRATCH/venv" -q
. "$SCRATCH/venv/bin/activate"
if [ -n "${CORR2_CLOUD_SCRATCH:-}" ]; then
  "$UV" pip install -q torch torchvision
else
  "$UV" pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
fi
. scripts/cluster/libero_env.sh
libero_env lingbot_va "$PLUS"
if [ "$PLUS" = 1 ] && [ -n "${CORR2_CLOUD_MAGICK:-}" ]; then
  # Torch and image imports can load Jammy's C++ and JPEG libraries before the pinned Magick codecs.
  export LD_PRELOAD="$MAGICK_HOME/lib/libstdc++.so.6:$MAGICK_HOME/lib/libjpeg.so.8${LD_PRELOAD:+:$LD_PRELOAD}"
fi
"$UV" pip freeze > "$RESULTS/pip_freeze.txt"
echo "env ready in $(( $(date +%s) - T0 ))s"

# Checkpoint download (24 GB, pinned revision) runs while the preflight tests do; HF stalls get retried.
REV=0e89d1e753019988aba484e8da2dc0810e264d9f
CK="$SCRATCH/checkpoints/lingbot"
download() {
  for i in 1 2 3 4 5; do
    timeout 1200 python -c "from huggingface_hub import snapshot_download as s; s('robbyant/lingbot-va-posttrain-libero-long', revision='$REV', local_dir='$CK', allow_patterns=['transformer/*', 'vae/*', 'text_encoder/*', 'tokenizer/*'])" && return 0
    echo "checkpoint download attempt $i failed"
  done
  return 1
}
if [ -z "${CORR2_CLOUD_SCRATCH:-}" ]; then
  download > "$SCRATCH/download.log" 2>&1 &
  DL=$!
fi

if [ "$PLUS" = 1 ]; then
  libero_plus_assets
  echo "LIBERO-Plus assets ready in $(( $(date +%s) - T0 ))s ($(du -sh "$LR/assets" | cut -f1))"
fi
python -m pytest -q -s -p no:cacheprovider tests/test_corr_capture.py "$PRE" \
  tests/test_lingbot_repeat.py 2>&1 | tee "$RESULTS/preflight.txt"  # pipefail: a failure ends the job
if [ -n "${CORR2_CLOUD_SCRATCH:-}" ]; then
  if grep -Eq '[0-9]+ skipped' "$RESULTS/preflight.txt"; then echo "Incomplete simulator preflight"; exit 1; fi
  if [ "${CORR2_CLOUD_PREFLIGHT:-0}" = 1 ]; then exit 0; fi
  download > "$RESULTS/checkpoint_download.log" 2>&1
else
  wait "$DL" || { cat "$SCRATCH/download.log"; echo "checkpoint download failed"; exit 1; }
fi
echo "checkpoint ready in $(( $(date +%s) - T0 ))s ($(du -sh "$CK" | cut -f1))"

echo "starting capture at $(( $(date +%s) - T0 ))s"
timeout -k 60 $(( STOP - $(date +%s) )) python scripts/corr2_capture.py --model lingbot_va --checkpoint "$CK" \
  --output-dir "$RESULTS" "$@"
# V4: the capture reads no LIBERO demonstration; the datasets folder LIBERO is pointed at stays empty.
[ -z "$(ls -A "$SCRATCH/libero_datasets")" ] || { echo "V4 FAIL: libero_datasets is not empty"; exit 1; }
echo "V4: libero_datasets is empty"
du -sh "$RESULTS"/* | tee "$RESULTS/sizes.txt"
echo "done in $(( $(date +%s) - T0 ))s"
