#!/usr/bin/env bash
# 从当前交付复制源码与唯一指定的开发输入。目标须为仓库外的新目录。
set -euo pipefail
umask 077
source_o=$(cd "$(dirname "$0")" && pwd)
source_root=$(cd "$source_o/../.." && pwd)
source_v="$source_root/code/v116/代码实现116"
stage=${1:?prepare or fit or compare}
root=$(realpath -m "${2:?fresh absolute work directory}")
case "$root/" in "$source_root/"* ) echo '需要单独的空白工作区' >&2; exit 1;; esac
O="$root/other/v116"
V="$root/code/v116/代码实现116"
R="$O/runtime"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$source_root/other/v1/lib"
unset PYTHONOPTIMIZE
function trace_open() {
    local trace="$1"
    shift
    strace -f -qq -s 400 -e trace=open,openat,openat2 -o "$R/$trace.log" "$@"
}
if [[ "$stage" == prepare ]]; then
    [[ ! -e "$root" ]]
    mkdir "$root"
    mkdir -p "$R" "$V/data" "$V/model"
    cp "$source_v"/{config.json,data_process.py,evaluate.py,main.py,model.py,predict.py,train.py} "$V/"
    cp "$source_o"/{split.py,access.py,compare.py,check.py,numeric.py,run.sh,协议.md,登记.md} "$O/"
    # run.sh 使用本批环境里预装的依赖目录。自备已安装依赖时无需此目录。
    if [[ -d "$source_root/other/v1/lib" ]]; then
        mkdir -p "$root/other/v1"
        ln -s "$source_root/other/v1/lib" "$root/other/v1/lib"
    fi
    cp "$source_v/data/tran_nn.csv" "$V/data/"
    cd "$V"
    trace_open split python "$O/split.py"
    cmp "$source_o/分折.csv" "$O/分折.csv"
    MTX_PROFILE=full MTX_ARM=B python model.py
    MTX_PROFILE=full MTX_ARM=B python "$O/numeric.py"
    for condition in full reduced; do
        MTX_PROFILE="$condition" MTX_ARM=A python "$O/numeric.py"
    done
    sha256sum *.py config.json "$O"/*.py "$O/run.sh" "$O/分折.csv" "$R/flow.so" > "$R/inputs.sha256"
    echo '分折与数值审计完成'
elif [[ "$stage" == fit ]]; then
    cd "$V"
    sha256sum --check --quiet "$R/inputs.sha256"
    test ! -e "$R/full_base.run.log"
    bash "$O/run.sh" full base
    python "$O/access.py" --base
    trace_open pilot python evaluate.py seal-base
    sha256sum "$O/基线冻结.csv" > "$R/pilot.sha256"
    sha256sum --check "$R/pilot.sha256"
    trace_open anchors python evaluate.py anchors
    for job in 'full B' 'reduced B' 'full A' 'reduced base' 'reduced A'; do
        read -r condition arm <<< "$job"
        bash "$O/run.sh" "$condition" "$arm"
    done
    python "$O/access.py"
    trace_open seal python evaluate.py seal-all
    sha256sum "$O/预测冻结.csv"
elif [[ "$stage" == compare ]]; then
    cd "$V"
    sha256sum --check --quiet "$R/inputs.sha256"
    test ! -e "$R/compare.log"
    trace_open compare python "$O/compare.py" "${3:?SHA-256 of frozen manifest from fit}"
    trace_open check python "$O/check.py"
    python "$O/check.py" --logs
    cmp "$O/筛选.csv" "$source_o/筛选.csv"
else
    exit 2
fi
