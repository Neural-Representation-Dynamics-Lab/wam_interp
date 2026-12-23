#!/usr/bin/env bash
# Use the same simulator environments as the locked capture. No policy is loaded.
set -euo pipefail
umask 077
: "${E6_DIR:?Use an absolute study directory outside the repository}"
group=$1
shift
[[ $group == idb || $group == ood ]]
[[ $E6_DIR == /* && $E6_DIR != / ]]
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
cap=${E6_CAPTURE:-$E6_DIR/capture}
cd "$cap"
[[ "$(git rev-parse HEAD)" == 8f5bfb66956abcdc71773f7b5ca3850d50c20cde ]]
export SCRATCH="$E6_DIR/sim/$group"
export LIBERO_CONFIG_PATH="$SCRATCH/libero_config" MODELSCOPE_CACHE="$SCRATCH/ms" XDG_CACHE_HOME="$SCRATCH/xdg"
export CUDA_VISIBLE_DEVICES="${E6_GPU:-0}" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
source "$SCRATCH/wan/bin/activate"
if [[ -d $SCRATCH/egl/runtime ]]; then
    export LD_LIBRARY_PATH="$SCRATCH/egl/runtime/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$SCRATCH/egl/runtime/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
fi
if [[ $group == ood ]]; then
    export MAGICK_HOME="$SCRATCH/magick"
    export LD_PRELOAD="$MAGICK_HOME/lib/libstdc++.so.6:$MAGICK_HOME/lib/libjpeg.so.8${LD_PRELOAD:+:$LD_PRELOAD}"
fi
export PYTHONPATH="$cap/scripts:$root/scripts/e6_geometry:$root/experiment_results/e6_goal_readers"
if [[ ${1:-} == --clock ]]; then
    [[ "$group" == idb && "$#" == 1 ]]
    exec python "$here/clock_probe.py" --manifest "$E6_DIR/manifest"
fi
python "$here/render.py" --manifest "$E6_DIR/manifest" --suite "$group" --out "$E6_DIR/paired-views" "$@"
