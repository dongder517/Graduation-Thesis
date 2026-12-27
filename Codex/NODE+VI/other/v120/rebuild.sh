#!/usr/bin/env bash
# 仅从批准的九个 Git 对象重建。目标必须是全新目录，不覆盖已有归档。
set -euo pipefail
umask 077
source_o=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$source_o" rev-parse --show-toplevel)
root=$(realpath -m "${1:?请指定独立的全新工作目录}")
case "$root/" in "$repo/"*) exit 1;; esac
test ! -e "$root"
mkdir "$root"
v="$root/code/v120/代码实现120"
o="$root/other/v120"
mkdir -p "$v/data" "$v/model" "$o/runtime"
src=d9bd0eedb515687ba6ed73b99f927d6bddcf39d4
count=0
while read -r blob digest name; do
    case "$name" in
        code/v119/代码实现119/config.json|code/v119/代码实现119/data_process.py|code/v119/代码实现119/evaluate.py|code/v119/代码实现119/main.py|code/v119/代码实现119/model.py|code/v119/代码实现119/predict.py|code/v119/代码实现119/train.py|other/v119/split.py) dest="$v/${name##*/}";;
        code/v115/代码实现115/data/tran_nn.csv) dest="$v/data/tran_nn.csv";;
        *) exit 1;;
    esac
    test ! -e "$dest"
    test "$(git -C "$repo" rev-parse "$src:Codex/NODE+VI/$name")" = "$blob"
    git -C "$repo" cat-file blob "$blob" > "$dest"
    test "$(sha256sum "$dest" | cut -d' ' -f1)" = "$digest"
    count=$((count+1))
done < "$source_o/源文件清单.txt"
test "$count" = 9
(cd "$v" && patch -s --fuzz=0 -p1 < "$source_o/源码.patch")
mv "$v/split.py" "$o/split.py"
for file in guard.py synthetic.py stages.sh access.py compare.py verify.py blind.py 源文件清单.txt 登记.md 方案.sha256 提示词.sha256 环境.json; do
    cp "$source_o/$file" "$o/"
done
cd "$root"
grep -v -E '/(分折.csv|准备核验.json)$' "$o/方案.sha256" | sha256sum --check --quiet
echo "已重建源码与原序开发表。请使用所列 Python 环境运行 stages.sh prepare。"
