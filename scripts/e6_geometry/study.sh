#!/usr/bin/env bash
# Finite stages for a new E6 experiment. Keep every output outside the source tree.
set -euo pipefail
umask 077
: "${E6_DIR:?Set an absolute working directory outside the repository}"
[[ "$E6_DIR" == /* && "$E6_DIR" != "/" ]]
here=$(cd "$(dirname "$0")" && pwd)
stage=$1
shift
cd "$here"
root=$E6_DIR
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES="${E6_GPU:-0}"
python=$root/reader/bin/python
models=$root/models
scores=$root/scores
out=$root/analysis
manifest=$root/manifest
sim=$here/simulator.sh
panels=(previous repeat development replication prospective)
policies=(fastwam_idm openwam fasterwam longwam_idm lingbot_va)
groups=(matched noaux cold rule schedule large)
common=(--manifest "$manifest" --geometry "$root/geometry")
seeds=(--seeds 20261220 20261221 20261222 --steps 2000 --batch 96)
warm=()
history=()
if [[ -n "${E6_LEGACY:-}" ]]; then
    warm=(--warm "$E6_LEGACY/v23.pt")
    history=(--legacy "$E6_LEGACY")
fi
mkdir -p "$out"
fit() {
    name=$1
    shift
    "$python" learn.py "${common[@]}" --out "$models/$name" --audit "$out/full_audit.json" "${seeds[@]}" "$@"
}
qwen() {
    [[ "$(git -C "$root/gr3" rev-parse HEAD)" == 65ec3e28aedaf8f0347f5ba6017b25c2ca7c8ea7 ]]
    HF_HUB_OFFLINE=1 PYTHONPATH="$root/gr3/scripts" "$python" hardq.py "${common[@]}" \
        --out "$models/${qfolder:-hardq0}" --audit "$out/full_audit.json" --base "$root/qwen" "$@"
}
score() {
    "$python" infer.py "${common[@]}" --audit "$out/full_audit.json" --models "$models" \
        --groups "${groups[@]}" --out "$scores" "${warm[@]}" "${history[@]}" "$@"
}
case "$stage" in
    select)
        for panel in "${panels[@]}"; do
            for group in idb ood; do bash "$sim" select "$group" "$panel"; done
        done
        ;;
    capture)
        for panel in "${panels[@]}"; do
            for model in "${policies[@]}"; do
                for group in idb ood; do bash "$sim" capture "$group" "$panel" "$model"; done
            done
        done
        ;;
    prepare)
        "$python" - <<'PY'
from pathlib import Path
import os
from cohorts import save, index, PANELS
root=Path(os.environ["E6_DIR"])
names=[*PANELS,"prospective"]
manifest=root/"manifest"
folders={key:str(root/"raw"/key) for key in names}
save(manifest/"roots.json",folders)
index(folders,manifest,3)
PY
        for group in idb ood; do bash "$sim" targets "$group"; done
        "$python" audit_inputs.py "$manifest" "$root/geometry" "$out/full_audit.json"
        "$python" exposure.py "$manifest" "$out/full_exposure.json" "$@"
        PYTHONPATH="$root/gr3/scripts" "$python" question_support.py "$manifest" "$out/question_support.json"
        ;;
    fit)
        # One group per invocation. A checkpointed group is never silently overwritten.
        case "$1" in
            matched)  fit matched "${warm[@]}" ;;
            noaux)    fit noaux "${warm[@]}" --arms both history --physical-weight 0 --spatial-weight 0 ;;
            cold)     fit cold --arms rgb both history ;;
            rule)     fit rule "${warm[@]}" --arms direct direct_history ;;
            schedule) fit schedule "${warm[@]}" --schedule --arms rgb both direct ;;
            large)    fit large "${warm[@]}" --side 224 --arms rgb ordering ;;
            hardq)    qwen --fit --evaluate dev ;;
            hardq1)   qfolder=hardq1 qwen --seed 1 --fit ;;
            hardq2)   qfolder=hardq2 qwen --seed 2 --fit ;;
            *) echo "Choose matched, noaux, cold, rule, schedule, large, hardq, hardq1 or hardq2" >&2; exit 2 ;;
        esac
        ;;
    freeze)
        score --split dev
        assignment=$(sha256sum "$root/raw/prospective/cohort-lock.json" | cut -d' ' -f1)
        "$python" freeze.py "${common[@]}" --scores "$scores" --out "$out/lock.json" \
            --hardq "$models/hardq0" --repeats "$models" --assignment "$assignment"
        ;;
    evaluate)
        split=$1
        : "${COMMITMENT:?Set the digest printed by the freeze stage}"
        [[ "$(sha256sum "$out/lock.json" | cut -d' ' -f1)" == "$COMMITMENT" ]]
        locked=(--lock "$out/lock.json" --commitment "$COMMITMENT")
        case "$split" in
            dev) ;;
            test|prospective)
                score --split "$split" "${locked[@]}"
                qwen --evaluate "$split"
                ;;
            *) echo "Choose dev, test or prospective" >&2; exit 2 ;;
        esac
        PYTHONPATH="$root/gr3/scripts" "$python" evaluate.py "${common[@]}" --scores "$scores" --out "$out" --hardq "$models/hardq0" \
            --split "$split" "${locked[@]}"
        ;;
    serving|repeats)
        split=$1
        : "${COMMITMENT:?Set the digest printed by the freeze stage}"
        tool=check_serving.py
        if [[ $stage == repeats ]]; then tool=qwen_repeats.py; fi
        HF_HUB_OFFLINE=1 PYTHONPATH="$root/gr3/scripts" "$python" "$tool" "${common[@]}" \
            --base "$root/qwen" --scores "$scores" --models "$models" --hardq "$models/hardq0" \
            --lock "$out/lock.json" --commitment "$COMMITMENT" --split "$split" --out "$out/$split/$stage.json"
        ;;
    *) echo "Choose select, capture, prepare, fit, freeze, evaluate, repeats or serving" >&2; exit 2 ;;
esac
