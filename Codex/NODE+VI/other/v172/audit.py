"""复核冻结对照和新任务的原生读写路径，临床输入不进入仓库。"""
from pathlib import Path
import ast
import json
import re
import shutil
import sys

import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v172/代码实现172"
D=V/"data"
R=O/"runtime"
sys.path.insert(0,str(V))
from evaluate import sha, PLAN, ARMS, PROFILES, decode_records


def cache():
    """只在准备阶段复制本地已冻结的对照文件，无需读评分标签。"""
    old=O.parents[1]/"code/v133/代码实现133"
    assert sha(O/"reference.csv")=="75ff57c19ff7cd97b9b90afd157bb4757773c859f27c203847beca724dadb449"
    prior=O.parent/"v165/分折.csv"
    assert sha(prior)=="311dd5861da1473aaad0f39d7f042dcbb54bf99a4b8f633ae8162650dcf0d177"
    old_plan=pd.read_csv(prior,index_col='fold')
    keep=old_plan.columns.difference(["full_fit","reduced_fit"])
    pd.testing.assert_frame_equal(old_plan[keep],PLAN[keep],check_exact=True)
    for r in pd.read_csv(O/"reference.csv").itertuples():
        for key, value in [(f"model/{r.tag}.pt",r.weights),(f"data/pred/{r.tag}.npy",r.prediction)]:
            if not (V/key).exists():
                shutil.copyfile(old/key,V/key)
            assert sha(V/key)==value


def shuffle():
    f, g=D/"private/r42_0.csv",D/"private/actual.csv"
    row=PLAN.loc["r42_0"]
    assert sha(f)==row.control and sha(g)==row.held
    a,b=[pd.read_csv(z,float_precision="round_trip") for z in [f,g]]
    pd.testing.assert_frame_equal(a.drop(columns="MTX"),b.drop(columns="MTX"),check_exact=True)
    np.testing.assert_array_equal(np.sort(a.MTX),np.sort(b.MTX))
    changed=int((a.MTX!=b.MTX).sum())
    assert changed>0
    print(json.dumps(dict(changed=changed,permuted=sha(f),pid=__import__("os").getpid())))


def trace(stage,pid,expected,probe=True):
    lines=(R/f"{stage}.{pid}").read_text().splitlines()
    assert not any(l.startswith(("connect(","socket(")) and "= -1" not in l for l in lines)
    if probe:
        assert any('"/dev/null"' in l and 'EACCES' in l for l in lines)
    obs=[]
    for line in lines:
        if not line.startswith(("open(","openat(","openat2(")) or "= -1" in line:
            continue
        file=Path(ast.literal_eval("b"+re.search(r'"[^"]*"',line)[0]).decode())
        if str(file)=="/proc/self/fd":
            continue
        if not file.is_absolute():
            file=(V/file).resolve()
        if not probe and not (file.is_relative_to(D) or file.is_relative_to(V/"model")):
            continue
        obs.append((str(file.relative_to(V)),bool(re.search("O_WRONLY|O_RDWR",line))))
    assert obs==expected,(pid,obs,expected)


def certify():
    lock=pd.read_csv(O/"预测冻结.csv",index_col="tag")
    assert len(lock)==152 and lock.index.is_unique
    rows=[]
    cachefile=O.parent/"v143"/"盲诊断.csv"
    assert sha(cachefile)=="c808e0d67e8db8230b32bddc0acbfe60f3ac5a3b437824cc90acc354980b67ed"
    prior=pd.read_csv(cachefile,float_precision="round_trip")
    blind=prior[prior.arm.isin(ARMS[:3])].to_dict("records")
    assert len(blind)==108
    for z in blind:
        key=z["task"]
        assert z["weights"]==lock.loc[key,"weights"] and z["query"]==lock.loc[key,"query"]
    controls=[]
    for p in PROFILES:
        name=p+"_N"
        check=json.loads((R/(name+".shuffle.json")).read_text())
        assert check["permuted"]==PLAN.loc["r42_0","control"] and check["changed"]>0
        trace("fit",check["pid"],[("data/private/r42_0.csv",False),("data/private/actual.csv",False)]*2+[("data/private/r42_0.csv",False)],False)
        tag=name+"_r42_0"
        for k in ("state","initial","prediction","scaler"):
            assert lock.loc[tag,k]==lock.loc[tag+"_control",k]
        controls.append(dict(task=tag,changed=check["changed"],unchanged=True))
        for kind in ("run","control"):
            for z in decode_records(R/(name+"."+kind+".jsonl")):
                task=z["task"]
                f=task.removeprefix(name+"_").removesuffix("_control")
                fit=z['kind']=="fit"
                src=[f"data/{p}/{f}.fit.csv"] if fit else [f"data/{p}/{f}.query.csv",f"model/{task}.pt"]
                out=f"model/{task}.pt" if fit else f"data/pred/{task}.npy"
                assert z["files"]==src and z["file_out"]==out and z["seccomp"]
                trace("fit",z["pid"],[(s,False) for s in src]+[(out,True)])
                rows.append(dict(task=task,kind=z["kind"],pid=z["pid"],verified=True))
        for a in ["N"]:
            for z in decode_records(R/f"{p}_{a}.blind.jsonl"):
                key=z["task"]
                assert key==p+"_"+a+"_"+z["fold"]
                rec=lock.loc[key]
                assert rec.query==z["query"] and rec.weights==z["weights"] and rec.n==z["n"]
                trace("blind",z["pid"],[(f"data/{p}/{z['fold']}.query.csv",False),(f"model/{key}.pt",False)])
                blind.append(z)
    for stage in ["fit","blind"]:
        access={int(t.suffix[1:]) for t in R.glob(stage+".*") if t.suffix[1:].isdigit() and "/data/private/" in t.read_text()}
        expected={json.loads((R/f"{p}_N.shuffle.json").read_text())["pid"] for p in PROFILES} if stage=="fit" else set()
        assert access==expected
    log=pd.DataFrame(rows)
    diag=pd.DataFrame(blind)
    assert len(log)==log.pid.nunique()==76 and len(diag)==diag.task.nunique()==144 and diag[diag.arm=="N"].pid.nunique()==36
    assert set(diag.task)=={k for k in lock.index if not k.endswith("_control")}
    log.to_csv(O/"访问记录.csv",index=False,mode="x")
    diag.to_csv(O/"盲诊断.csv",index=False,mode="x")
    pd.DataFrame(controls).to_csv(O/"负控.csv",index=False,mode="x")
    print("Audit PASS",len(log),len(diag))


if __name__=="__main__":
    assert __debug__
    {"cache":cache,"shuffle":shuffle,"certify":certify}[sys.argv[1]]()
