#!/usr/bin/env bash
# 只从固定父提交取授权的七文件、准备器和开发数据，再应用源码补丁。
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$src" rev-parse --show-toplevel)
ref=47a155af84803b3d4dba9ec2f2726e9fe4c1015f
root=$(realpath -m "${1:?请指定私有新目录}")
case "$root/" in "$repo/"*) exit 1;; esac
test ! -e "$root"
mkdir "$root"
v="$root/code/v122/代码实现122"
o="$root/other/v122"
mkdir -p "$v/data" "$v/model" "$o/runtime"
count=0
while read -r blob sha file;do
    case "$file" in
        code/v119/代码实现119/config.json|code/v119/代码实现119/data_process.py|code/v119/代码实现119/model.py|code/v119/代码实现119/train.py|code/v119/代码实现119/evaluate.py|code/v119/代码实现119/predict.py|code/v119/代码实现119/main.py|other/v119/split.py)
            dest="$v/${file##*/}";;
        code/v115/代码实现115/data/tran_nn.csv) dest="$v/data/tran_nn.csv";;
        *) continue;;
    esac
    test ! -e "$dest"
    test "$(git -C "$repo" rev-parse "$ref:Codex/NODE+VI/$file")" = "$blob"
    git -C "$repo" cat-file blob "$blob" > "$dest"
    test "$(sha256sum "$dest" |cut -d' ' -f1)" = "$sha"
    count=$((count+1))
done < "$src/源文件清单.txt"
test "$count" = 9
(cd "$v" && patch -s --fuzz=0 -p1 < "$src/源码.patch")
mv "$v/split.py" "$o/split.py"
for f in guard.py access.py compare.py verify.py support.py transport.py synthetic.py blind.py stages.sh 源文件清单.txt 参考附件.sha256 环境.json 方案.sha256 登记.md;do
    cp "$src/$f" "$o/"
done
cd "$src/../.."
for f in code/v122/*/{代码实现步骤122,关键思路122,关键问题122}.md;do
    if test -f "$f"; then
        mkdir -p "$root/$(dirname "$f")"
        cp "$f" "$root/$f"
    fi
done
cd "$root"
grep -vE '/(分折.csv|准备核验.json|输入覆盖.csv)$' "$o/方案.sha256" |sha256sum --quiet -c
echo '源码与开发表校验通过，下一阶段为 prepare。'
