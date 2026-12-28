#!/usr/bin/env bash
set -euo pipefail
umask 077
O=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$O/../.." && pwd)
R="$O/runtime"
cd "$ROOT/code/v123/代码实现123"
mkdir -p "$R" data model
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$R/lib"
unset PYTHONOPTIMIZE
function trace_stage() {
    local name="$1"
    shift
    if compgen -G "$R/$name.trace.*" >/dev/null; then echo "跟踪文件已存在 $name"; return 1; fi
    strace -ff -qq -s 500 -e trace=open,openat,openat2,socket,connect -o "$R/$name.trace" \
        python -u "$O/guard.py" "$@"
}
function confirm_sha() {
    test "$(sha256sum "$1" |cut -d' ' -f1)" = "$2"
}
function restore_truth() {
    mv data/private/r42_0.csv data/private/permuted.csv
    mv data/private/actual.csv data/private/r42_0.csv
}
function run_arm() {
    export MTX_PROFILE="$1" MTX_ARM="$2"
    local task="$1_$2"
    echo "start $task $(date -u +%T)"
    trace_stage "$task.run" main.py > "$R/$task.run.jsonl"
    test ! -e data/private/actual.csv
    mv data/private/r42_0.csv data/private/actual.csv
    mv data/private/permuted.csv data/private/r42_0.csv
    trap restore_truth EXIT
    trace_stage "$task.shuffle" "$O/access.py" shuffle > "$R/$task.shuffle.json"
    trace_stage "$task.control" main.py --control > "$R/$task.control.jsonl"
    restore_truth
    trap - EXIT
    echo "finished $task $(date -u +%T)"
}
function check_lock() {
    (cd "$ROOT" && sha256sum --quiet -c other/v123/方案.sha256)
}
case "$1" in
prepare)
    trace_stage prepare "$O/split.py"
    trace_stage support "$O/support.py"
    for pf in full reduced; do MTX_PROFILE="$pf" MTX_ARM=X python "$O/guard.py" "$O/synthetic.py"; done
    sha256sum "$O/分折.csv"
    ;;
base)
    check_lock
    run_arm full base
    trace_stage initial_access "$O/access.py" base
    trace_stage seal_base evaluate.py seal-base
    ;;
fit)
    check_lock
    confirm_sha "$O/基线冻结.csv" "$2"
    trace_stage anchor evaluate.py anchors
    for job in "reduced base" "full P" "reduced P" "full X" "reduced X"; do
        read -r pf which_arm <<< "$job"
        run_arm "$pf" "$which_arm"
    done
    trace_stage audit "$O/access.py" all
    trace_stage seal evaluate.py seal-all
    sha256sum "$O/预测冻结.csv"
    ;;
blind)
    check_lock
    confirm_sha "$O/预测冻结.csv" "$2"
    for pf in full reduced; do
        for a in base P X; do
            export MTX_PROFILE="$pf" MTX_ARM="$a"
            trace_stage "${pf}_$a.blind" "$O/blind.py" > "$R/${pf}_$a.blind.jsonl"
        done
    done
    trace_stage audit_blind "$O/access.py" blind "$2"
    ;;
score)
    check_lock
    confirm_sha "$O/预测冻结.csv" "$2"
    trace_stage compare "$O/compare.py" "$2"
    trace_stage verify "$O/verify.py" "$2"
    trace_stage transport "$O/transport.py" "$2"
    trace_stage review "$O/access.py" review
    ;;
*) exit 2;;
esac
