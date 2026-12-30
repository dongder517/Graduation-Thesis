#!/bin/bash
# 在 Codex/NODE+VI 运行。输入和历史对照均须由本地已核验副本提供。
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
root=$PWD
o="$root/other/v166"
r="$o/runtime"
v="$root/code/v166/代码实现166"
mkdir -p "$r"
cd "$v"
run() {
 local label="$1"
 shift
 echo "$(date -u +%T) $label"
 python -B "$o/guard.py" "$@" 2>"$r/$label.log" || { grep -v '^PYOPEN ' "$r/$label.log"|tail -20;return 1; }
}
tracked() {
 local label="$1"
 echo "$(date -u +%T) $label"
 strace -ff -qq -s 512 -e trace=open,openat,openat2,socket,connect -o "$r/$label" python -B -u "$o/guard.py" "$o/batch.py" "$label" 2>"$r/$label.log" || { grep -v '^PYOPEN ' "$r/$label.log"|tail -20;return 1; }
}
check() { (cd "$root" && sha256sum --quiet -c "$o/锁定.sha256"); }
case "$1" in
prep)
 run split "$o/split.py"
 run support "$o/support.py"
 run synthetic "$o/batch.py" prepare ;;
fit)
 check
 run cache "$o/audit.py" cache
 tracked fit
 check
 run seal evaluate.py seal-all
 sha256sum "$o/预测冻结.csv" >"$r/frozen.sha256" ;;
blind)
 check
 sha256sum --quiet -c "$r/frozen.sha256"
 tracked blind ;;
audit)
 check
 sha256sum --quiet -c "$r/frozen.sha256"
 run certify "$o/audit.py" certify
 sha256sum "$o/盲诊断.csv" "$o/访问记录.csv" "$o/负控.csv" >"$r/checked.sha256" ;;
score)
 check
 sha256sum --quiet -c "$r/frozen.sha256" "$r/checked.sha256"
 lock=$(cut -d' ' -f1 "$r/frozen.sha256")
 run anchors evaluate.py anchors
 run compare "$o/compare.py" "$lock"
 run verify "$o/verify.py" "$lock"
 run transport "$o/transport.py" "$lock" ;;
*) exit 2 ;;
esac
