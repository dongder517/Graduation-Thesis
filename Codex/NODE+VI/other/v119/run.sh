#!/usr/bin/env bash
set -euo pipefail
O=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$O/../.." && pwd)
cd "$ROOT/code/v119/代码实现119"
export PYTHONPATH="$ROOT/other/v1/lib" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MTX_PROFILE="$1" MTX_ARM="$2"
tag="$1_$2"
test ! -e "$O/runtime/$tag.run.log"
test ! -e "$O/runtime/$tag.control.log"
if [[ "$tag" != full_base ]]; then test -s "$O/基线复验.csv"; fi
function execute_fold_set() {
    local kind="$1"
    shift
    strace -f -qq -s 400 -e trace=open,openat,openat2 -o "$O/runtime/$tag.$kind.log" \
        python -u main.py "$@" > "$O/runtime/$tag.$kind.jsonl"
}
function restore_original_labels() {
    mv data/private/r42_0.csv data/private/permuted.csv
    mv data/private/actual.csv data/private/r42_0.csv
}
echo "start $tag $(date -u +%T)"
execute_fold_set run
test ! -e data/private/actual.csv
mv data/private/r42_0.csv data/private/actual.csv
mv data/private/permuted.csv data/private/r42_0.csv
trap restore_original_labels EXIT
execute_fold_set control --control
echo "completed $tag $(date -u +%T)"
