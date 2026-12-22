#!/usr/bin/env bash
# Use a private working volume. The reader checkout and legacy capture checkout stay separate.
set -euo pipefail
umask 077
: "${E6_DIR:?Set an absolute working directory outside the repository}"
[[ "$E6_DIR" == /* && "$E6_DIR" != "/" ]]
here=$(cd "$(dirname "$0")" && pwd)
cap=${E6_CAPTURE:-$E6_DIR/capture}
assets=${E6_ASSETS:-$E6_DIR/assets}
cd "$cap"
[[ "$(git rev-parse HEAD)" == 8f5bfb66956abcdc71773f7b5ca3850d50c20cde ]]
stage=$1
group=$2
shift 2
[[ $group == idb || $group == ood ]]
locks=$cap/scripts/cluster/corr2_cloud
export SCRATCH="$E6_DIR/sim/$group" RESULTS="$E6_DIR/setup/$group"
mkdir -p "$SCRATCH" "$RESULTS"
export LIBERO_CONFIG_PATH="$SCRATCH/libero_config" MODELSCOPE_CACHE="$SCRATCH/ms" XDG_CACHE_HOME="$SCRATCH/xdg"
export UV_CACHE_DIR="$E6_DIR/uv" UV_PYTHON_INSTALL_DIR="$E6_DIR/python" HF_HOME="$E6_DIR/hf"
export CUDA_VISIBLE_DEVICES="${E6_GPU:-0}" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export DIFFSYNTH_MODEL_BASE_PATH="$assets/wan_assets" DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export UV_BUILD_CONSTRAINT="$locks/build.txt" CORR2_CLOUD_MAGICK="$locks/magick.txt"

if [[ $stage == prepare ]]; then
    if [[ -e "$SCRATCH/prepared" ]]; then echo "Already prepared $group"; exit 0; fi
    UV=$(command -v uv)
    plus=0
    [[ $group == idb ]] || plus=1
    source "$locks/egl.sh"
    source scripts/cluster/libero_env.sh
    export UV_CONSTRAINT="$locks/capture.txt"
    if [[ ! -e "$SCRATCH/wan-good" ]]; then
        "$UV" venv --allow-existing --python 3.10.19 "$SCRATCH/wan"
        source "$SCRATCH/wan/bin/activate"
        "$UV" pip install -q torch torchvision diffusers
        libero_env fastwam,fasterwam,longwam,lingbot_va "$plus"
        "$UV" pip freeze > "$RESULTS/wan.txt"
        printf '%s\n' "$LR" > "$SCRATCH/LR"
        touch "$SCRATCH/wan-good"
        deactivate
    fi
    LR=$(cat "$SCRATCH/LR")
    if [[ $group == ood && ! -f "$SCRATCH/assets-ready" ]]; then
        source "$SCRATCH/wan/bin/activate"
        libero_plus_assets
        touch "$SCRATCH/assets-ready"
        deactivate
    fi
    grep -Ev '^(transformers|huggingface-hub|tokenizers|hf-xet)==' "$locks/capture.txt" > "$SCRATCH/open.txt"
    printf '%s\n' 'transformers==5.20.2' 'huggingface-hub==1.33.0' 'tokenizers==0.23.3' 'hf-xet==1.8.2' >> "$SCRATCH/open.txt"
    export UV_CONSTRAINT="$SCRATCH/open.txt"
    "$UV" venv --allow-existing --python 3.10.19 "$SCRATCH/open"
    source "$SCRATCH/open/bin/activate"
    extra=libero
    [[ $plus == 0 ]] || extra=libero_plus
    "$UV" pip install -q torch torchvision -e ".[openwam,$extra]" pytest h5py
    if [[ $plus == 1 ]]; then
        cv=$(python -c "import importlib.metadata as m; print(m.version('opencv-python'))")
        "$UV" pip uninstall -q opencv-python
        "$UV" pip install -q "opencv-python-headless==$cv"
    fi
    "$UV" pip install -q -e "$LR/../.." --no-deps --config-settings editable_mode=compat
    "$UV" pip freeze > "$RESULTS/open.txt"
    touch "$SCRATCH/prepared"
    exit
fi

venv=wan
if [[ $stage == capture && ${2:-} == openwam ]]; then venv=open; fi
source "$SCRATCH/$venv/bin/activate"
if [[ -d $SCRATCH/egl/runtime ]]; then
    export LD_LIBRARY_PATH="$SCRATCH/egl/runtime/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$SCRATCH/egl/runtime/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
fi
if [[ $group == ood ]]; then
    export MAGICK_HOME="$SCRATCH/magick"
    export LD_PRELOAD="$MAGICK_HOME/lib/libstdc++.so.6:$MAGICK_HOME/lib/libjpeg.so.8${LD_PRELOAD:+:$LD_PRELOAD}"
fi
export PYTHONPATH="$cap/scripts:$here/../../experiment_results/e6_goal_readers"
case $stage in
    assets)
        python "$locks/pilot_assets.py" "$assets"
        python - "$assets" <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
import sys
snapshot_download("robbyant/lingbot-va-posttrain-libero-long",
    revision="0e89d1e753019988aba484e8da2dc0810e264d9f",
    allow_patterns=["transformer/*","vae/*","text_encoder/*","tokenizer/*"],
    local_dir=Path(sys.argv[1])/"lingbot_va",max_workers=3)
PY
        ;;
    select)
        python "$here/capture.py" --root "$E6_DIR/raw" --suite "$group" --panel "$1" --select
        ;;
    capture)
        checkpoint="$assets/$2"
        if [[ $2 == fasterwam ]]; then checkpoint="$checkpoint/libero"; fi
        python "$here/capture.py" --root "$E6_DIR/raw" --suite "$group" --panel "$1" --model "$2" --checkpoint "$checkpoint" "${@:3}"
        ;;
    targets)
        python "$here/extract.py" "$group" "$E6_DIR/manifest" "$E6_DIR/geometry" "$@"
        ;;
    *) echo "Expected prepare, assets, select, capture, or targets" >&2; exit 2 ;;
esac
