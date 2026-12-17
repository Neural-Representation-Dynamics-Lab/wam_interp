#!/bin/bash
# CORR2 analysis of one capture directory: CoTracker3 + Qwen2.5-VL-7B measures (GPU), then the CPU analysis.
# Results go to $HOME/kv_results/<OUT_NAME>-<jobid>. Pass variables through the environment, e.g.
#   EPISODES=~/kv_results/<capture-run>/episodes OUT_NAME=corr2_pilot \
#     fq submit wam_interp <owner> 100 ~/kv_results/corr2_pilot-%j scripts/cluster/corr2.sbatch
# Optional: CLASSES=<LIBERO-Plus task_classification.json> (cross-check of OOD categories), MANUAL=<manual_labels.json>.
#SBATCH -p general
#SBATCH --gres=gpu:l4:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -J corr2
# GPU: L4 (x86). On GB10 (sm_121) torch 2.7.1 cu128 NVRTC rejects the arch inside Qwen2.5-VL (job 25332).

set -euo pipefail
: "${EPISODES:?set EPISODES}" "${OUT_NAME:?set OUT_NAME}"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -d "$REPO/src" ] || REPO="${REPO/#\/nethome\//\/nethome-instruction\/}"
HOME_DIR="$HOME"; ls "$HOME_DIR" >/dev/null 2>&1 || HOME_DIR="${HOME/#\/nethome\//\/nethome-instruction\/}"
[ -d "$EPISODES" ] || EPISODES="${EPISODES/#\/nethome\//\/nethome-instruction\/}"
RESULTS="${CORR2_CLOUD_OUTPUT:-$HOME_DIR/kv_results/${OUT_NAME}-${SLURM_JOB_ID:-local}}"; mkdir -p "$RESULTS"
# Weights (Qwen ~16 GB, CoTracker) and the venv live in /dev/shm, counted in --mem; removed on exit.
SCRATCH="${CORR2_CLOUD_SCRATCH:-/dev/shm/${USER}-corr2-${SLURM_JOB_ID:-local}}"; mkdir -p "$SCRATCH"
if [ -z "${CORR2_CLOUD_SCRATCH:-}" ]; then
  cleanup() { rm -rf "$SCRATCH"; }; trap cleanup EXIT; trap 'cleanup; exit 143' TERM INT
fi

export UV_CACHE_DIR="$SCRATCH/uv" UV_PYTHON_INSTALL_DIR="$SCRATCH/py" HF_HOME="$SCRATCH/hf" TORCH_HOME="$SCRATCH/torch"
export XDG_CACHE_HOME="$SCRATCH/xdg" HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CORR2_CLOUD_GPU:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)}"
# Stop 10 min before the walltime so a kill never drains the node.
if [ -n "${CORR2_CLOUD_STOP:-}" ]; then STOP=$CORR2_CLOUD_STOP; else
  STOP=$(( $(date +%s) + $(squeue -h -j "${SLURM_JOB_ID}" -o %L | awk -F'[-:]' '{n=NF; s=$n+60*$(n-1); if(n>2)s+=3600*$(n-2); if(n>3)s+=86400*$(n-3); print s}') - 600 ))
fi
UV="${CORR2_CLOUD_UV:-$HOME_DIR/.local/bin/uv}"
if [ "$(uname -m)" = aarch64 ]; then  # DGX Spark (GB10): the home uv is x86_64
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$SCRATCH/uvbin" UV_NO_MODIFY_PATH=1 sh >/dev/null
  UV="$SCRATCH/uvbin/uv"
fi
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} gpu=$CUDA_VISIBLE_DEVICES episodes=$EPISODES results=$RESULTS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$RESULTS/nvidia-smi.csv"

if [ -n "${CORR2_CLOUD_SCRATCH:-}" ]; then
  mkdir "$SCRATCH/wam_interp"
  git -C "$REPO" archive HEAD | tar -x -C "$SCRATCH/wam_interp"
else
  cp -r "$REPO" "$SCRATCH/wam_interp"
fi
cd "$SCRATCH/wam_interp"
{ git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --porcelain; } > "$RESULTS/source_state.txt" 2>&1 || true
sha256sum scripts/corr2/*.py scripts/cluster/corr2.sbatch | tee "$RESULTS/analysis_sha256.txt"

"$UV" venv --python "${CORR2_CLOUD_PYTHON:-3.10}" "$SCRATCH/venv" -q
. "$SCRATCH/venv/bin/activate"
if [ -n "${CORR2_CLOUD_SCRATCH:-}" ]; then
  "$UV" pip install -q torch torchvision
else
  "$UV" pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
fi
"$UV" pip install -q -e . "numpy>=1.26,<2" "einops>=0.8" "Pillow>=10" pytest "transformers==4.57.6" "accelerate>=1.0" \
  "huggingface-hub>=0.34,<1" ${CORR2_CLOUD_SCRATCH:+scipy}
"$UV" pip freeze > "$RESULTS/pip_freeze.txt"

# V1 preflight: the known-answer tests must pass on this node before any number is produced.
python -m pytest -q -p no:cacheprovider tests/test_corr2.py | tee "$RESULTS/pytest_corr2.txt"

if [ "${CORR2_CLOUD_PREFLIGHT:-0}" = 1 ]; then exit 0; fi
cd scripts
timeout -k 60 $(( STOP - $(date +%s) )) python -m corr2.run measure --episodes "$EPISODES" --out "$RESULTS"
timeout -k 60 $(( STOP - $(date +%s) )) python -m corr2.run analyze --episodes "$EPISODES" --out "$RESULTS" \
  ${CLASSES:+--classes "$CLASSES"} ${MANUAL:+--manual "$MANUAL"}
if [ "${CORR2_CLOUD_READERS:-}" = ood ]; then
  export PYTHONPATH="$PWD:$PWD/corr2_confirm"
  for reader in conf sens; do
    python "corr2_confirm/$reader.py" "$EPISODES" "$RESULTS/measures" > "$RESULTS/ood_$reader.json.tmp"
    mv "$RESULTS/ood_$reader.json.tmp" "$RESULTS/ood_$reader.json"
  done
fi
echo "done; results in $RESULTS"
