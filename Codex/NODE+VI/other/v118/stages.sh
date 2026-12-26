#!/usr/bin/env bash
set -euo pipefail
umask 077
O=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$O/../.." && pwd)
cd "$ROOT/code/v118/代码实现118"
R="$O/runtime"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$ROOT/other/v1/lib"
function trace_stage() {
    local name="$1"
    shift
    test ! -e "$R/$name.log"
    strace -f -qq -s 400 -e trace=open,openat,openat2 -o "$R/$name.log" "$@"
}
function confirm_digest() {
    test "$(sha256sum "$1" | cut -d' ' -f1)" = "$2"
}
case "$1" in
prepare)
    mkdir -p data model "$R"
    trace_stage split python "$O/split.py"
    for profile in full reduced; do MTX_PROFILE="$profile" MTX_ARM=new python "$O/numeric.py"; done
    ;;
base)
    confirm_digest "$O/分折.csv" ca5c5e1e6f7e7b16294fa3bc8746f0cafde7c9b8a8b84807e71249aecd6a0099
    bash "$O/run.sh" full base
    python "$O/access.py" --base
    trace_stage pilot python evaluate.py seal-base
    ;;
fit)
    confirm_digest "$O/基线冻结.csv" "$2"
    trace_stage anchors python evaluate.py anchors
    bash "$O/run.sh" reduced base
    bash "$O/run.sh" full new
    bash "$O/run.sh" reduced new
    python "$O/access.py"
    trace_stage seal python evaluate.py seal-all
    ;;
compare)
    confirm_digest "$O/预测冻结.csv" "$2"
    trace_stage compare python -u "$O/compare.py" "$2"
    trace_stage check python -u "$O/check.py"
    python "$O/check.py" --logs
    ;;
*) exit 2 ;;
esac
