# LIBERO (ID, --tasks) or LIBERO-Plus (OOD, --variants) for the CORR2 capture jobs, all in job scratch. Sourced from
# the repo copy with the venv active; uses UV, SCRATCH, RESULTS and LIBERO_CONFIG_PATH.
#   libero_env EXTRA PLUS    installs the package with EXTRA, the simulator and its config; sets LR (the libero
#                            package dir) and PRE (the simulator's preflight test)
#   libero_plus_assets       downloads the LIBERO-Plus scene assets into LR

libero_env() {
  local extra=$1 plus=$2
  if [ "$plus" = 1 ]; then
    # LIBERO-Plus's env wrapper imports wand, which loads ImageMagick's MagickWand from MAGICK_HOME. The nodes have
    # none (probe 12975), so a conda-forge build goes into scratch. With libstdc++ 14 its libraries need at most
    # GLIBCXX_3.4.32, which the GB10 nodes' own libstdc++ (Ubuntu 24.04, GCC 14) has, whichever loads first; none is
    # libEGL or libGL. x86_64: the same pins (both exist on conda-forge), untested; the Plus preflight checks it first.
    case "$(uname -m)" in aarch64) MP=linux-aarch64;; x86_64) MP=linux-64;; *) echo "no ImageMagick pin for $(uname -m)"; exit 1;; esac
    curl -LsSf "https://conda.anaconda.org/conda-forge/$MP/micromamba-2.10.0-0.tar.bz2" | tar -xj -C "$SCRATCH" bin/micromamba
    local -a magick_args=(-c conda-forge --override-channels imagemagick=7.1.2_27 libstdcxx=14 libgcc=14)
    if [ -n "${CORR2_CLOUD_MAGICK:-}" ]; then magick_args=(-f "$CORR2_CLOUD_MAGICK"); fi
    HOME="$SCRATCH" "$SCRATCH/bin/micromamba" create -q -y --no-rc -r "$SCRATCH/mamba" -p "$SCRATCH/magick" \
      "${magick_args[@]}"
    HOME="$SCRATCH" "$SCRATCH/bin/micromamba" list --no-rc -r "$SCRATCH/mamba" -p "$SCRATCH/magick" > "$RESULTS/magick_list.txt"
    export MAGICK_HOME="$SCRATCH/magick"
    "$UV" pip install -q -e ".[$extra,libero_plus]" pytest Pillow h5py  # libero_plus = libero + wand, scikit-image
    # robosuite's opencv-python loads the node's GLib (2.80) through Qt; the conda libgobject MagickWand needs wants
    # g_string_copy (GLib 2.86+), so after import cv2 wand cannot load it (magdiag 25889). Headless cv2 has no GLib.
    CV=$(python -c "import importlib.metadata as m; print(m.version('opencv-python'))")
    "$UV" pip uninstall -q opencv-python && "$UV" pip install -q "opencv-python-headless==$CV"
    git clone -q --depth 1 --no-checkout https://github.com/sylvestf/LIBERO-plus.git "$SCRATCH/LIBERO-plus"
    PREV=$(python -c "from wam_interp.evaluations.LIBERO_PLUS.config import LIBERO_PLUS_REVISION as r; print(r)")
    git -C "$SCRATCH/LIBERO-plus" fetch -q --depth 1 origin "$PREV"
    git -C "$SCRATCH/LIBERO-plus" checkout -q --detach "$PREV"
    "$UV" pip install -q -e "$SCRATCH/LIBERO-plus" --no-deps --config-settings editable_mode=compat
    LR="$SCRATCH/LIBERO-plus/libero/libero" PRE=tests/test_corr_capture_plus.py
  else
    "$UV" pip install -q -e ".[$extra,libero]" pytest Pillow h5py  # robosuite.utils.camera_utils imports h5py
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
}

libero_plus_assets() {  # a 6.4 GB zip at a pinned dataset revision, extracted into the checkout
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
