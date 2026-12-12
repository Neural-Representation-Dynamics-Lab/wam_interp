#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Follow-up: bash scripts/cluster/corr2-cloud.sh repeat {idb,ood} {1042,2042}'
    echo 'Usage: bash scripts/cluster/corr2-cloud.sh doctor | clean | preflight {plus,id,measure} | capture {ood-1..ood-10,idb-a,idb-b} | measure {ood,idb} EPISODES'
}
fail() { echo "$*" >&2; exit 2; }
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
scratch_root=${CORR2_SCRATCH_ROOT:-${TMPDIR:-/tmp}/corr2-$UID}
results_root=${CORR2_RESULTS_ROOT:-$HOME/kv_results/corr2}
case ${1:-} in
    clean)
        [[ $# == 1 ]] || { usage; exit 2; }
        [[ -d $scratch_root ]] || exit 0
        for dir in "$scratch_root"/job.*; do
            [[ -d $dir && ! -L $dir && -O $dir && -f $dir/.corr2-job && ! -L $dir/.corr2-job ]] || continue
            ( flock -n 9 || exit 0; rm -rf -- "$dir"; echo "Removed $dir" ) 9<"$dir/.corr2-job"
        done
        exit 0 ;;
    doctor|capture|preflight|measure|repeat) mode=$1; shift ;;
    *) usage; exit 2 ;;
esac

[[ $(uname -sm) == "Linux x86_64" ]] || fail "Cloud locks require Linux x86_64."
uv=${CORR2_UV:-$HOME/.local/bin/uv}
[[ -x $uv ]] || fail "Install uv 0.13.12 as described in docs/corr2_cloud.md."
[[ $("$uv" --version) == "uv 0.13.12 "* ]] || fail "Expected uv 0.13.12"
for program in git nvidia-smi curl flock tar bzip2 timeout sha256sum cc; do
    command -v "$program" >/dev/null || fail "Missing $program"
done
gpu=${CORR2_GPU:-${CUDA_VISIBLE_DEVICES:-0}}
[[ $gpu =~ ^[0-9]+$ ]] || fail "Select one visible numeric NVIDIA device with CORR2_GPU."
nvidia-smi -i "$gpu" --query-gpu=name,uuid,driver_version,memory.total,memory.free --format=csv
locks=$repo/scripts/cluster/corr2_cloud
(cd "$repo/scripts/corr2_confirm" && sha256sum -c "$locks/readers.sha256")
if [[ $mode == doctor ]]; then
    [[ $# == 0 ]] || fail "doctor takes no arguments"
    git rev-parse HEAD
    free -h
    echo "scratch=$scratch_root results=$results_root"
    df -h /dev/shm "$repo"
    exit 0
fi
[[ -z $(git status --porcelain --untracked-files=normal) ]] || fail "Commit or move checkout changes before running."
export CORR2_CLOUD_PREFLIGHT=0
case "$mode" in
    preflight)
        [[ $# == 1 ]] || fail "Choose plus, id or measure."
        export CORR2_CLOUD_PREFLIGHT=1
        name="preflight-$1-$(date -u +%Y%m%dT%H%M%SZ)-$$"
        case $1 in
            plus) stage=capture; args=(--variants 10) ;;
            id) stage=capture; args=(--tasks 0) ;;
            measure) stage=measure; export EPISODES="$repo"; args=() ;;
            *) fail "Unknown preflight: $1" ;;
        esac ;;
    repeat)
        [[ $# == 2 && ( $1 == ood || $1 == idb ) && ( $2 == 1042 || $2 == 2042 ) ]] || fail "Specify suite and repeat seed."
        stage=capture; name="repeat-$1-$2"
        if [[ $1 == ood ]]; then
            read -r -a ids <<< "$(xargs < experiment_results/fastwam_e7_rescue/variants.txt)"
            [[ ${#ids[@]} == 49 ]] || fail "Unexpected variant count"
            args=(--variants "${ids[@]}" --inits 0)
        else
            args=(--tasks {0..9} --inits 7 8)
        fi
        args+=(--seed "$2" --branch-every 0 --video-seeds 4 --action-seeds 2 --terminal-control) ;;
    capture)
        [[ $# == 1 ]] || fail "Specify one handoff batch."
        stage=capture; name=$1
        case $name in
            ood-[1-9]|ood-10)
                read -r -a ids <<< "$(xargs -n 5 < experiment_results/fastwam_e7_rescue/variants.txt | sed -n "${name#ood-}p")"
                (( ${#ids[@]} > 0 )) || fail "Batch is empty"
                args=(--variants "${ids[@]}" --inits 0) ;;
            idb-a) args=(--tasks 0 1 2 3 4 --inits 7 8) ;;
            idb-b) args=(--tasks 5 6 7 8 9 --inits 7 8) ;;
            *) fail "Unknown capture batch: $name" ;;
        esac
        args+=(--seed 42 --branch-every 0 --video-seeds 4 --action-seeds 2) ;;
    measure)
        [[ $# == 2 && ( $1 == ood || $1 == idb ) ]] || fail "Specify ood or idb, then a directory containing assembled episodes."
        EPISODES=$(realpath -e "$2")
        export EPISODES
        stage=measure; name=an-$1; args=()
        # Compare episode stems to the registered design before spending GPU time.
        python3 - "$1" "$EPISODES" <<'PY'
from pathlib import Path
import sys
group, directory = sys.argv[1], Path(sys.argv[2])
variants = Path("experiment_results/fastwam_e7_rescue/variants.txt").read_text().split()
if group == "ood":
    stems = {f"libero_plus_t{int(v):02d}_i00_s42" for v in variants}
else:
    stems = {f"libero_10_t{t:02d}_i{i:02d}_s42" for t in range(10) for i in (7, 8)}
for extension in ("npz", "json"):
    actual = {p.stem for p in directory.glob(f"*.{extension}") if p.is_file()}
    if actual != stems:
        raise SystemExit(f"{extension}: missing {sorted(stems - actual)}, unexpected {sorted(actual - stems)}")
PY
        export CORR2_CLOUD_READERS="$1" ;;
esac

umask 077
mkdir -p -- "$scratch_root" "$results_root"
scratch_root=$(realpath "$scratch_root")
results_root=$(realpath "$results_root")
case "$results_root/" in "$scratch_root/"*|"$repo/"*) fail "Choose durable results storage outside scratch and the checkout." ;; esac
case "$scratch_root/" in "$results_root/"*|"$repo/"*) fail "Choose scratch outside the checkout and results tree." ;; esac
export CORR2_CLOUD_OUTPUT="$results_root/$name"
mkdir -- "$CORR2_CLOUD_OUTPUT" || fail "Result directory already exists: $CORR2_CLOUD_OUTPUT"
CORR2_CLOUD_SCRATCH=$(mktemp -d "$scratch_root/job.XXXXXXXX")
export CORR2_CLOUD_SCRATCH
exec 9>"$CORR2_CLOUD_SCRATCH/.corr2-job"
flock -n 9
finish() {
    rc=$?
    printf '%s\n' "$rc" > "$CORR2_CLOUD_OUTPUT/exit_code"
    rm -rf -- "$CORR2_CLOUD_SCRATCH"
}
trap finish EXIT
export TMPDIR="$CORR2_CLOUD_SCRATCH/tmp"
mkdir "$TMPDIR"
export CORR2_CLOUD_UV="$uv" CORR2_CLOUD_PYTHON=3.10.19 CORR2_CLOUD_GPU="$gpu"
export UV_CONSTRAINT="$locks/$stage.txt" CORR2_CLOUD_MAGICK="$locks/magick.txt"
export UV_BUILD_CONSTRAINT="$locks/build.txt"
export CORR2_CLOUD_STOP=$(( $(date +%s) + 8 * 3600 ))
export SLURM_SUBMIT_DIR="$repo"
export OUT_NAME="corr2/$name"
{
    date -u; hostname; uname -smr; git rev-parse HEAD; "$uv" --version
    nvidia-smi -i "$gpu" --query-gpu=name,uuid,driver_version,memory.total --format=csv
    printf 'mode=%s name=%s stage=%s device=%s\n' "$mode" "$name" "$stage" "$gpu"
    printf 'args='; printf '%q ' "${args[@]}"; printf '\n'
    sha256sum "$UV_CONSTRAINT" "$UV_BUILD_CONSTRAINT" "$CORR2_CLOUD_MAGICK"
} > "$CORR2_CLOUD_OUTPUT/cloud_run.txt"
if [[ $stage == capture ]]; then
    bash scripts/cluster/corr2_capture.sbatch "$name" "${args[@]}" 2>&1 | tee "$CORR2_CLOUD_OUTPUT/job.log"
else
    bash scripts/cluster/corr2.sbatch 2>&1 | tee "$CORR2_CLOUD_OUTPUT/job.log"
fi
