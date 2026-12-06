#!/bin/bash
# SEM1 (tasks/corr2.md): Fast-WAM Optional IDM under E7's scripted futures, slowed down or dimmed
# (scripts/sem1_scripted_edits.py), in the LIBERO-Plus checkout as E7 ran. E7's checkpoint and Wan assets staged in
# /dev/shm (fastwam_idm.sh). Argument: the run name. Results go to $HOME/kv_results/sem1/<run>:
#   fq submit wam_interp sem1 20 ~/kv_results/sem1/sem1-a scripts/cluster/sem1.sbatch sem1-a
#SBATCH -p general
#SBATCH --gres=gpu:gb10:1
##SBATCH --gres=gpu:l40s:1  # L40S fallback: use this line instead of the one above
#SBATCH -c 16
#SBATCH --mem=100G
#SBATCH -t 3:00:00
#SBATCH -J corr2
#SBATCH -o /nethome-instruction/pi34/logs/%x-%j.log

set -euo pipefail
RUN=$1
PLUS=1  # E7's ID starts are the original libero_10 tasks, listed by the LIBERO-Plus install
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -d "$REPO/src" ] || REPO="${REPO/#\/nethome\//\/nethome-instruction\/}"
HOME_DIR="$HOME"; ls "$HOME_DIR" >/dev/null 2>&1 || HOME_DIR="${HOME/#\/nethome\//\/nethome-instruction\/}"
RESULTS="$HOME_DIR/kv_results/sem1/$RUN"
[ ! -e "$RESULTS/rows.json" ] || { echo "$RESULTS already has rows.json"; exit 2; }
mkdir -p "$RESULTS"
SCRATCH="/dev/shm/${USER}-sem1-${SLURM_JOB_ID}"; mkdir -p "$SCRATCH"
cleanup() { rm -rf "$SCRATCH"; }; trap cleanup EXIT; trap 'cleanup; exit 143' TERM INT

# Stop 10 min before the walltime so the node is not drained by a failed kill (vault Futurama README).
left() { local t=$1 d=0 a b c; case $t in *-*) d=${t%%-*}; t=${t#*-};; esac; IFS=: read -r a b c <<< "$t"
  if [ -z "$c" ]; then echo $(( 10#$d * 86400 + 10#$a * 60 + 10#$b )); else echo $(( 10#$d * 86400 + 10#$a * 3600 + 10#$b * 60 + 10#$c )); fi; }
STOP=$(( $(date +%s) + $(left "$(squeue -h -j "$SLURM_JOB_ID" -o %L)") - 600 ))

export UV_CACHE_DIR="$SCRATCH/uv" UV_PYTHON_INSTALL_DIR="$SCRATCH/py" HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/xdg"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/inductor" TRITON_CACHE_DIR="$SCRATCH/triton"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$SCRATCH/libero_config"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_DISABLE_XET=1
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
find src scripts tests -name '*.py' -o -name '*.sbatch' -o -name '*.sh' | sort | xargs sha256sum > "$RESULTS/source_sha256.txt"

T0=$(date +%s)
"$UV" venv --python 3.10 "$SCRATCH/venv" -q && . "$SCRATCH/venv/bin/activate"
"$UV" pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
. scripts/cluster/libero_env.sh
. scripts/cluster/fastwam_idm.sh
libero_env fastwam "$PLUS"
"$UV" pip freeze > "$RESULTS/pip_freeze.txt"
echo "env ready in $(( $(date +%s) - T0 ))s"

# Checkpoint and Wan assets download while the preflight tests run (fastwam_idm.sh).
fastwam_idm_download > "$SCRATCH/download.log" 2>&1 &
DL=$!

if [ "$PLUS" = 1 ]; then
  libero_plus_assets
  echo "LIBERO-Plus assets ready in $(( $(date +%s) - T0 ))s ($(du -sh "$LR/assets" | cut -f1))"
fi
python -m pytest -q -s -p no:cacheprovider tests/test_sem1.py "$PRE" 2>&1 | tee "$RESULTS/preflight.txt"  # pipefail
wait "$DL" || { cat "$SCRATCH/download.log"; echo "checkpoint download failed"; exit 1; }
fastwam_idm_verify
echo "checkpoint ready in $(( $(date +%s) - T0 ))s ($(du -sh "$CK" "$W" | cut -f1 | tr '\n' ' '))"
df -h /dev/shm | tail -1

echo "starting SEM1 at $(( $(date +%s) - T0 ))s"
timeout -k 60 $(( STOP - $(date +%s) )) python scripts/sem1_scripted_edits.py --output-dir "$RESULTS" \
  --checkpoint "$CK/libero_optional_idm_2cam224.pt" --dataset-stats "$CK/libero_optional_idm_2cam224_dataset_stats.json"
du -sh "$RESULTS" | tee "$RESULTS/sizes.txt"
echo "done in $(( $(date +%s) - T0 ))s"
