#!/bin/bash
# Faster-WAM future K/V experiments on one GPU (HCE@CoC "Futurama" Slurm).
#
# Usage, from the copied checkout on the cluster:
#   sbatch scripts/experiments/fasterwam_kv.sbatch [--script future] <CLI arguments>
# e.g.
#   sbatch -J kv-smoke -t 1:30:00 scripts/experiments/fasterwam_kv.sbatch \
#     --experiment all --cross-observation --task-ids 0 1 --output-name smoke
# --script kv (default) runs fasterwam_kv_sweep.py; --script future runs
# fasterwam_future_sweep.py (stage-3 open-loop experiments).
#
# Everything large (venv, checkpoint, Wan assets, LIBERO source, caches) lives
# in a job-scoped /dev/shm directory that is deleted on exit. Results are written
# straight to $HOME/kv_results/<output-name>-<jobid>, so a job killed at its
# walltime keeps every unit it finished.
#SBATCH -p general
#SBATCH --gres=gpu:l40:1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 2:00:00
#SBATCH -J fasterwam-kv
#SBATCH -o %x-%j.out

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
# /nethome/<user> is a self-referencing symlink on compute nodes; the autofs
# map that actually serves home is /nethome-instruction/<user>.
[ -d "$REPO/src" ] || REPO="${REPO/#\/nethome\//\/nethome-instruction\/}"
HOME_DIR="$HOME"
ls "$HOME_DIR" >/dev/null 2>&1 || HOME_DIR="${HOME/#\/nethome\//\/nethome-instruction\/}"

OUTPUT_NAME="run"
SCRIPT="kv"
WAN_SOURCE="modelscope"
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --output-name) OUTPUT_NAME="$2"; shift 2 ;;
    --script) SCRIPT="$2"; shift 2 ;;
    # Original Wan T5/VAE .pth from Hugging Face instead of the converted ModelScope copies (same keys, faster).
    --wan-hf) WAN_SOURCE="huggingface"; ARGS+=(--model-overrides model.redirect_common_files=false); shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
case "$SCRIPT" in
  kv) CLI=scripts/experiments/fasterwam_kv_sweep.py ;;
  future) CLI=scripts/experiments/fasterwam_future_sweep.py ;;
  *) echo "unknown --script $SCRIPT"; exit 2 ;;
esac
RESULTS="$HOME_DIR/kv_results/${OUTPUT_NAME}-${SLURM_JOB_ID:-local}"
mkdir -p "$RESULTS"

SCRATCH="/dev/shm/${USER}-kv-${SLURM_JOB_ID:-local}"
cleanup() {
  if [ -n "${PARTIAL_PID:-}" ]; then kill "$PARTIAL_PID" 2>/dev/null || true; fi
  rm -rf "$SCRATCH"
}
trap cleanup EXIT
trap 'cleanup; exit 143' TERM INT
mkdir -p "$SCRATCH"
# COMPACT_HOOK=<python script>: write results to scratch, then let the hook copy a compact version to home (for
# --record runs, whose latents would not fit the home quota). Every 15 min the small outputs (no traj latents, no
# captured future frames) are copied to $RESULTS_HOME/partial, so a job killed at its walltime keeps finished units.
RESULTS_HOME="$RESULTS"
if [ -n "${COMPACT_HOOK:-}" ]; then
  RESULTS="$SCRATCH/results/$(basename "$RESULTS_HOME")"
  mkdir -p "$RESULTS"
  ( while sleep 900; do rsync -a --exclude traj --exclude futures "$RESULTS/" "$RESULTS_HOME/partial/"; done ) &
  PARTIAL_PID=$!
fi

export UV_CACHE_DIR="$SCRATCH/uv-cache" UV_PYTHON_INSTALL_DIR="$SCRATCH/uv-python"
export HF_HOME="$SCRATCH/hf" TORCHINDUCTOR_CACHE_DIR="$SCRATCH/inductor" TRITON_CACHE_DIR="$SCRATCH/triton"
export MODELSCOPE_CACHE="$SCRATCH/modelscope" XDG_CACHE_HOME="$SCRATCH/xdg"
export DIFFSYNTH_DOWNLOAD_SOURCE="$WAN_SOURCE" DIFFSYNTH_MODEL_BASE_PATH="$SCRATCH/wan_assets"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$SCRATCH/libero_config"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
UV="$HOME_DIR/.local/bin/uv"
if [ "$(uname -m)" = aarch64 ]; then   # DGX Spark (GB10) nodes: the home uv is x86_64, so fetch an aarch64 one
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$SCRATCH/uvbin" UV_NO_MODIFY_PATH=1 sh >/dev/null
  UV="$SCRATCH/uvbin/uv"
fi

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} repo=$REPO results=$RESULTS scratch=$SCRATCH"
# Slurm binds no GPU on these nodes (vault infra/futurama/README), so without a pick every job runs on GPU 0;
# robosuite's EGL context follows CUDA_VISIBLE_DEVICES.
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used \
  --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$RESULTS/nvidia-smi.csv"
df -h /dev/shm | tail -1

# Work from a scratch copy so installs never write into the home checkout.
cp -r "$REPO" "$SCRATCH/wam_interp"
cd "$SCRATCH/wam_interp"
git rev-parse HEAD > "$RESULTS/git_revision.txt" 2>/dev/null || true
git status --porcelain > "$RESULTS/git_status.txt" 2>/dev/null || true
git diff HEAD > "$RESULTS/git_diff.patch" 2>/dev/null || true

T0=$(date +%s)
"$UV" venv --python 3.10 "$SCRATCH/venv" -q
source "$SCRATCH/venv/bin/activate"
"$UV" pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
"$UV" pip install -q -e ".[fasterwam,libero]" pytest
echo "env ready in $(( $(date +%s) - T0 ))s"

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

# CPU unit tests on the exact environment the experiment uses.
OMP_NUM_THREADS=4 python -m pytest tests/test_fasterwam_kv.py tests/test_fasterwam_future.py tests/test_fasterwam.py \
  tests/test_traj.py -q \
  2>&1 | tail -3 | tee "$RESULTS/pytest.txt"

T1=$(date +%s)
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("hustvl/FasterWAM", revision="6bf9471ced6919a15ab8fded89f7772f5060c44b",
                  local_dir="$SCRATCH/checkpoints/fasterwam",
                  allow_patterns=["libero/step_021700.pt", "libero/dataset_stats.json"])
PY
echo "checkpoint downloaded in $(( $(date +%s) - T1 ))s"

python "$CLI" \
  --checkpoint "$SCRATCH/checkpoints/fasterwam/libero/step_021700.pt" \
  --dataset-stats "$SCRATCH/checkpoints/fasterwam/libero/dataset_stats.json" \
  --checkpoint-revision 6bf9471ced6919a15ab8fded89f7772f5060c44b \
  --output "$RESULTS" "${ARGS[@]}"

if [ "$SCRIPT" = kv ] && [ -s "$RESULTS/rows.jsonl" ]; then
  python scripts/experiments/plot_kv_sweep.py "$RESULTS" || echo "plotting failed; raw results are intact"
fi
if [ -n "$(find "$RESULTS" -path '*/traj/ep*.npz' -print -quit)" ]; then
  python scripts/experiments/plot_traj.py "$RESULTS"
fi
python scripts/experiments/plot_future.py "$RESULTS" --out "$RESULTS/figures_stage3" \
  || echo "stage-3 plotting failed; raw results are intact"
if [ -n "${COMPACT_HOOK:-}" ]; then
  kill "$PARTIAL_PID" 2>/dev/null || true
  python "$COMPACT_HOOK" "$RESULTS" "$RESULTS_HOME"
  rm -rf "$RESULTS_HOME/partial"
  RESULTS="$RESULTS_HOME"
fi
echo "done in $(( $(date +%s) - T0 ))s; results in $RESULTS"
