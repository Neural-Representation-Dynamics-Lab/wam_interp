#!/usr/bin/env bash
# Isolate the pinned capture source, the PR 56 reader and the training environment.
set -euo pipefail
umask 077
: "${E6_DIR:?Choose an absolute work directory outside this repository}"
[[ "$E6_DIR" == /* && "$E6_DIR" != / ]]
here=$(cd "$(dirname "$0")" && pwd)
source_url=https://github.com/Neural-Representation-Dynamics-Lab/wam_interp.git
mkdir -p "$E6_DIR"
export UV_CACHE_DIR="$E6_DIR/uv" UV_PYTHON_INSTALL_DIR="$E6_DIR/python" HF_HOME="$E6_DIR/hf"
export CUDA_VISIBLE_DEVICES="${E6_GPU:-0}" PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
python="$E6_DIR/reader/bin/python"
pin() {
    local dest="$E6_DIR/$1" sha="$2"
    if [[ ! -e "$dest" ]]; then
        git init -q "$dest"
        git -C "$dest" remote add origin "$source_url"
        git -C "$dest" fetch --depth 1 origin "$sha"
        git -C "$dest" checkout --detach FETCH_HEAD
    fi
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$sha" ]]
    git -C "$dest" diff --exit-code HEAD -- >/dev/null
}
case "$1" in
    sources)
        pin capture 8f5bfb66956abcdc71773f7b5ca3850d50c20cde
        pin gr3 65ec3e28aedaf8f0347f5ba6017b25c2ca7c8ea7
        ;;
    reader)
        if [[ ! -e "$python" ]]; then uv venv --python 3.11.18 "$E6_DIR/reader"; fi
        uv pip install --python "$python" -r "$here/reader-requirements.txt"
        cd "$here"
        PYTHONPATH="$E6_DIR/gr3/scripts" "$python" - <<'PY'
import sys, torch
from gr3 import reader, data, metrics, run
from transformers import AutoModelForImageTextToText
from peft import PeftModel
from freeze import code_hashes
if sys.version_info[:3] != (3, 11, 18) or torch.version.cuda != "12.8":
    raise RuntimeError("Check the CPython version and CUDA build")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("This study needs CUDA bf16")
print("Reader imports OK", torch.__version__, torch.cuda.get_device_name(0), len(code_hashes()))
PY
        ;;
    qwen)
        cd "$here"
        "$python" - <<'PY'
import os, hashlib
from pathlib import Path
from huggingface_hub import snapshot_download
from hardq import REVISION
from predict_qwen import BASE_WEIGHTS
target=Path(os.environ["E6_DIR"])/"qwen"
snapshot_download("Qwen/Qwen3-VL-2B-Instruct", revision=REVISION, local_dir=target,
                  allow_patterns=["*.json", "*.txt", "model.safetensors"], max_workers=3)
with (target/"model.safetensors").open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != BASE_WEIGHTS:
        raise RuntimeError("Wrong Qwen base")
print("Verified Qwen base", REVISION)
PY
        ;;
    *) echo "Choose sources, reader or qwen" >&2; exit 2 ;;
esac
