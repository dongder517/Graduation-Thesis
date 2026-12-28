#!/usr/bin/env bash
set -euo pipefail
umask 077
O=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$O/../.." && pwd)
R="$O/runtime"
cd "$ROOT/code/v136/代码实现136"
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
function check_lock() {
    (cd "$ROOT" && sha256sum --quiet -c other/v136/方案.sha256)
}
case "$1" in
prepare)
    trace_stage prepare "$O/split.py"
    trace_stage support "$O/support.py"
    trace_stage synthetic "$O/batch.py" prepare
    sha256sum "$O/分折.csv"
    ;;
base)
    check_lock
    trace_stage pilot "$O/batch.py" base
    trace_stage initial_access "$O/access.py" base
    trace_stage seal_base evaluate.py seal-base
    ;;
fit)
    check_lock
    confirm_sha "$O/基线冻结.csv" "$2"
    trace_stage batch "$O/batch.py" fit
    trace_stage audit "$O/access.py" all
    trace_stage seal evaluate.py seal-all
    sha256sum "$O/预测冻结.csv"
    ;;
blind)
    check_lock
    confirm_sha "$O/预测冻结.csv" "$2"
    trace_stage numerical "$O/batch.py" blind
    trace_stage audit_blind "$O/access.py" blind "$2"
    ;;
score)
    check_lock
    confirm_sha "$O/预测冻结.csv" "$2"
    trace_stage anchor evaluate.py anchors
    trace_stage compare "$O/compare.py" "$2"
    trace_stage verify "$O/verify.py" "$2"
    trace_stage transport "$O/transport.py" "$2"
    trace_stage review "$O/access.py" review
    ;;
*) exit 2;;
esac
