"""核验 strace 与任务清单，只发布进程级文件路径及计数。"""
from pathlib import Path
from collections import defaultdict
import re
import csv
import sys

O=Path(__file__).resolve().parent
RT=O/"runtime"


def accesses(path):
    bypid=defaultdict(list)
    partial={}
    for line in path.read_text().splitlines():
        if "<unfinished ...>" in line:
            partial[line.split()[0]]=line.split("<unfinished ...>")[0]
            continue
        if " resumed>" in line:
            line=partial.pop(line.split()[0])+line.split(" resumed>",1)[1]
        m=re.match(r'^(\d+)\s+(?:open|openat|openat2)\(.*?"([^"]+)"(.*)\s+= (-?\d+)',line)
        if not m:
            continue
        pid,name,flags,fd=m.groups()
        name=bytes(name,"utf8").decode("unicode_escape").encode("latin1").decode("utf8",errors="replace")
        bypid[int(pid)].append((name,"O_WRONLY" in flags,int(fd)>=0))
    assert not partial
    return bypid


def audit(pilot):
    sys.path.insert(0,str(O.parents[1]/"code/v116/代码实现116"))
    from evaluate import decode_records
    tasks=["full_base"] if pilot else [s+"_"+m for s in ("full","reduced") for m in ("base","A","B")]
    rows=[]
    for task in tasks:
        for tag in ("run","control"):
            path=RT/(task+"."+tag)
            log=accesses(Path(str(path)+".log"))
            items=list(decode_records(Path(str(path)+".jsonl")))
            assert len(items)==(36 if tag=="run" else 2)
            for item in items:
                group=log.pop(item["pid"])
                data=[(p.split("代码实现116/")[-1],w) for p,w,ok in group
                      if ok and "代码实现116/" in p and "/proc/" not in p]
                assert data==[(f,False) for f in item["files"]]+[(item["file_out"],True)],data
                assert any(p=="/dev/null" and not ok for p,w,ok in group)
                assert not any(ok and ("/private/" in p or "tran_nn.csv" in p) for p,w,ok in group)
                assert not any(ok and not w and "代码实现116" not in p and
                               p not in ["/proc/self/fd","/etc/ld.so.cache"] and
                               "libseccomp" not in p for p,w,ok in group)
                denied=sum(not ok for p,w,ok in group)
                rows.append(dict(task=item["task"],stage=item["kind"],pid=item["pid"],
                                 inputs="|".join(item["files"]),output=item["file_out"],denied_or_missing=denied,
                                 seconds=item["seconds"],seccomp=item["seccomp"]))
            for group in log.values():
                assert not any(ok and ("代码实现116/data/" in p or "代码实现116/model/" in p)
                               for p,w,ok in group)
    if not pilot:
        with (O/"访问记录.csv").open("x") as fp:
            out=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    print("ACCESS PASS",len(rows))


if __name__=="__main__":
    audit("--base" in sys.argv)
