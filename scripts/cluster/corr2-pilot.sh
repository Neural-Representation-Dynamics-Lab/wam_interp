#!/usr/bin/env bash
# Task 0, two ID starts and the two task-0 variants in the LingBot handoff. No branches.
set -euo pipefail
umask 077
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
: "${PILOT_ROOT:?Set PILOT_ROOT to a new directory outside the repository}"
[[ $PILOT_ROOT = /* && $PILOT_ROOT != "$PWD"/* && $PILOT_ROOT != "$PWD" ]]
[[ $# == 2 && ( $2 == idb || $2 == ood ) ]]
stage=$1
group=$2
UV=${CORR2_UV:-$HOME/.local/bin/uv}
root=$PILOT_ROOT/scratch
SCRATCH=$root/$group
RESULTS=$PILOT_ROOT/pilot/$group
locks=$PWD/scripts/cluster/corr2_cloud
mkdir -p "$SCRATCH" "$RESULTS"
export HF_HOME="$root/hf" UV_CACHE_DIR="$root/uv" UV_PYTHON_INSTALL_DIR="$root/py"
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 TOKENIZERS_PARALLELISM=false
export LIBERO_CONFIG_PATH="$SCRATCH/libero_config"
export CUDA_VISIBLE_DEVICES=${CORR2_GPU:-0} MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export DIFFSYNTH_MODEL_BASE_PATH="$root/assets/wan_assets" DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
export MODELSCOPE_CACHE="$SCRATCH/ms" XDG_CACHE_HOME="$SCRATCH/xdg"
export CORR2_CLOUD_MAGICK="$locks/magick.txt"
export UV_BUILD_CONSTRAINT="$locks/build.txt"
if [[ $group == ood ]]; then
    plus=1; args=(--variants 305 2402 --inits 0); pre=tests/test_corr_capture_plus.py
else
    plus=0; args=(--tasks 0 --inits 7 8); pre=tests/test_corr_capture_libero.py
fi
if [[ $stage == prepare ]]; then
    cat "$locks/capture.txt" "$locks/pilot-wan.txt" > "$SCRATCH/wan.txt"
    export UV_CONSTRAINT="$SCRATCH/wan.txt"
    . "$locks/egl.sh"
    . scripts/cluster/libero_env.sh
    "$UV" venv --python 3.10.19 "$SCRATCH/wan"
    . "$SCRATCH/wan/bin/activate"
    "$UV" pip install -q torch torchvision diffusers
    libero_env fastwam,fasterwam,longwam "$plus"
    if [[ $plus == 1 ]]; then libero_plus_assets; fi
    "$UV" pip freeze > "$RESULTS/wan.txt"
    deactivate
    # OpenWAM requires Transformers 5 and its matching hub client.
    grep -Ev '^(transformers|huggingface-hub|tokenizers|hf-xet)==' "$locks/capture.txt" > "$SCRATCH/open.txt"
    cat "$locks/pilot-open.txt" >> "$SCRATCH/open.txt"
    export UV_CONSTRAINT="$SCRATCH/open.txt"
    "$UV" venv --python 3.10.19 "$SCRATCH/open"
    . "$SCRATCH/open/bin/activate"
    extra=libero
    [[ $plus == 0 ]] || extra=libero_plus
    "$UV" pip install -q torch torchvision -e ".[openwam,$extra]" pytest h5py
    if [[ $plus == 1 ]]; then
        CV=$(python -c "import importlib.metadata as m; print(m.version('opencv-python'))")
        "$UV" pip uninstall -q opencv-python
        "$UV" pip install -q "opencv-python-headless==$CV"
    fi
    "$UV" pip install -q -e "$LR/../.." --no-deps --config-settings editable_mode=compat
    "$UV" pip freeze > "$RESULTS/open.txt"
    touch "$SCRATCH/prepared"
    exit
fi
[[ -f $SCRATCH/prepared ]]
case $stage in
    fastwam_idm|fasterwam|longwam_idm) env=wan ;;
    openwam) env=open ;;
    *) echo "Expected prepare or a pilot backend" >&2; exit 2 ;;
esac
. "$SCRATCH/$env/bin/activate"
if [[ -d $SCRATCH/egl/runtime ]]; then
    export LD_LIBRARY_PATH="$SCRATCH/egl/runtime/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$SCRATCH/egl/runtime/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
fi
if [[ $plus == 1 ]]; then
    export MAGICK_HOME="$SCRATCH/magick"
    export LD_PRELOAD="$MAGICK_HOME/lib/libstdc++.so.6:$MAGICK_HOME/lib/libjpeg.so.8${LD_PRELOAD:+:$LD_PRELOAD}"
fi
out="$RESULTS/$stage"
mkdir -p "$out"
git rev-parse HEAD > "$out/revision"
ck="$root/assets/$stage"
[[ $stage != fasterwam ]] || ck="$ck/libero"
python -m pytest -q -p no:cacheprovider "$pre" | tee "$out/tests.txt"
grep -q 'passed' "$out/tests.txt"
if grep -q 'skipped' "$out/tests.txt"; then exit 1; fi
for seed in 42 1042 2042; do
    if [[ -f $out/$seed/done ]]; then continue; fi
    mkdir "$out/$seed"
    python scripts/corr2_capture.py --model "$stage" --checkpoint "$ck" "${args[@]}" \
        --seed "$seed" --branch-every 0 --video-seeds 4 --action-seeds 2 --output-dir "$out/$seed"
    [[ -z $(ls -A "$SCRATCH/libero_datasets") ]]
    touch "$out/$seed/done"
done
