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
#SBATCH -o /nethome-instruction/pi34/logs/%x-%j.log

set -euo pipefail
RUN=$1; shift
case " $* " in *" --variants "*) PLUS=1;; *) PLUS=0;; esac
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -d "$REPO/src" ] || REPO="${REPO/#\/nethome\//\/nethome-instruction\/}"
HOME_DIR="$HOME"; ls "$HOME_DIR" >/dev/null 2>&1 || HOME_DIR="${HOME/#\/nethome\//\/nethome-instruction\/}"
RESULTS="$HOME_DIR/kv_results/corr2/$RUN"
[ ! -e "$RESULTS/episodes" ] || { echo "$RESULTS already has episodes"; exit 2; }
mkdir -p "$RESULTS"
SCRATCH="/dev/shm/${USER}-corr2-${SLURM_JOB_ID}"; mkdir -p "$SCRATCH"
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
find src scripts tests -name '*.py' -o -name '*.sbatch' | sort | xargs sha256sum > "$RESULTS/source_sha256.txt"

T0=$(date +%s)
"$UV" venv --python 3.10 "$SCRATCH/venv" -q && . "$SCRATCH/venv/bin/activate"
"$UV" pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
if [ "$PLUS" = 1 ]; then
  # LIBERO-Plus's env wrapper imports wand, which loads ImageMagick's MagickWand from MAGICK_HOME. The nodes have none
  # (probe 12975), so a conda-forge build goes into scratch. With libstdc++ 14 its libraries need at most GLIBCXX_3.4.32,
  # which the GB10 nodes' own libstdc++ (Ubuntu 24.04, GCC 14) has, whichever loads first; none is libEGL or libGL.
  # x86_64: the same pins (both exist on conda-forge), untested; the Plus preflight checks ImageMagick first.
  case "$(uname -m)" in aarch64) MP=linux-aarch64;; x86_64) MP=linux-64;; *) echo "no ImageMagick pin for $(uname -m)"; exit 1;; esac
  curl -LsSf "https://conda.anaconda.org/conda-forge/$MP/micromamba-2.10.0-0.tar.bz2" | tar -xj -C "$SCRATCH" bin/micromamba
  HOME="$SCRATCH" "$SCRATCH/bin/micromamba" create -q -y --no-rc -r "$SCRATCH/mamba" -p "$SCRATCH/magick" \
    -c conda-forge --override-channels imagemagick=7.1.2_27 libstdcxx=14 libgcc=14
  HOME="$SCRATCH" "$SCRATCH/bin/micromamba" list --no-rc -r "$SCRATCH/mamba" -p "$SCRATCH/magick" > "$RESULTS/magick_list.txt"
  export MAGICK_HOME="$SCRATCH/magick"
  "$UV" pip install -q -e ".[lingbot_va,libero_plus]" pytest Pillow h5py  # libero_plus = libero + wand, scikit-image
  git clone -q --depth 1 --no-checkout https://github.com/sylvestf/LIBERO-plus.git "$SCRATCH/LIBERO-plus"
  PREV=$(python -c "from wam_interp.evaluations.LIBERO_PLUS.config import LIBERO_PLUS_REVISION as r; print(r)")
  git -C "$SCRATCH/LIBERO-plus" fetch -q --depth 1 origin "$PREV"
  git -C "$SCRATCH/LIBERO-plus" checkout -q --detach "$PREV"
  "$UV" pip install -q -e "$SCRATCH/LIBERO-plus" --no-deps --config-settings editable_mode=compat
  LR="$SCRATCH/LIBERO-plus/libero/libero" PRE=tests/test_corr_capture_plus.py
else
  "$UV" pip install -q -e ".[lingbot_va,libero]" pytest Pillow h5py  # robosuite.utils.camera_utils imports h5py
  git clone -q --depth 1 --no-checkout --branch master https://github.com/Lifelong-Robot-Learning/LIBERO.git "$SCRATCH/LIBERO"
  git -C "$SCRATCH/LIBERO" fetch -q --depth 1 origin 8f1084e3132a39270c3a13ebe37270a43ece2a01
  git -C "$SCRATCH/LIBERO" checkout -q --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
  "$UV" pip install -q -e "$SCRATCH/LIBERO" --no-deps --config-settings editable_mode=compat
  LR="$SCRATCH/LIBERO/libero/libero" PRE=tests/test_corr_capture_libero.py
fi
mkdir -p "$LIBERO_CONFIG_PATH" "$SCRATCH/libero_datasets"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $LR
bddl_files: $LR/bddl_files
init_states: $LR/init_files
datasets: $SCRATCH/libero_datasets
assets: $LR/assets
EOF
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
download > "$SCRATCH/download.log" 2>&1 &
DL=$!

if [ "$PLUS" = 1 ]; then  # LIBERO-Plus scene assets: a 6.4 GB zip at a pinned dataset revision, extracted into the checkout
  assets() {
    for i in 1 2 3; do
      timeout 1200 python - "$LR" "$SCRATCH/plus_zip" <<'PY' && return 0
import os, sys, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

path = hf_hub_download("Sylvest/LIBERO-plus", "assets.zip", repo_type="dataset",
                       revision="dd2bd61b7d9a6fef1abc52d606e983b41886a149", local_dir=sys.argv[2])
with zipfile.ZipFile(path) as z:
    for m in z.infolist():  # entries sit under the authors' own path (.../LIBERO-plus-0/assets/...)
        if "assets/" in m.filename:
            m.filename = m.filename[m.filename.index("assets/"):]
            z.extract(m, Path(sys.argv[1]))
os.remove(path)
PY
      echo "assets download attempt $i failed"
    done
    return 1
  }
  assets
  echo "LIBERO-Plus assets ready in $(( $(date +%s) - T0 ))s ($(du -sh "$LR/assets" | cut -f1))"
fi
python -m pytest -q -s -p no:cacheprovider tests/test_corr_capture.py "$PRE" \
  tests/test_lingbot_repeat.py 2>&1 | tee "$RESULTS/preflight.txt"  # pipefail: a failure ends the job
wait "$DL" || { cat "$SCRATCH/download.log"; echo "checkpoint download failed"; exit 1; }
echo "checkpoint ready in $(( $(date +%s) - T0 ))s ($(du -sh "$CK" | cut -f1))"

echo "starting capture at $(( $(date +%s) - T0 ))s"
timeout -k 60 $(( STOP - $(date +%s) )) python scripts/corr2_capture.py --model lingbot_va --checkpoint "$CK" \
  --output-dir "$RESULTS" "$@"
# V4: the capture reads no LIBERO demonstration; the datasets folder LIBERO is pointed at stays empty.
[ -z "$(ls -A "$SCRATCH/libero_datasets")" ] || { echo "V4 FAIL: libero_datasets is not empty"; exit 1; }
echo "V4: libero_datasets is empty"
du -sh "$RESULTS"/* | tee "$RESULTS/sizes.txt"
echo "done in $(( $(date +%s) - T0 ))s"
