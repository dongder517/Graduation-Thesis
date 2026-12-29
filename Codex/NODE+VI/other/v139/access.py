"""依照操作系统跟踪核验允许的临床文件，并汇总控制与诊断。"""
import os
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v139/代码实现139"
D=V/"data"
R=O/"runtime"
sys.path.insert(0,str(V))
from evaluate import sha,PLAN,ARMS,PROFILES,decode_records


def clinical(path):
    hits=[]
    denied=0
    probe=False
    for line in path.read_text().splitlines():
        if line.startswith(("connect(","socket(")):
            assert " = -1 " in line
            continue
        if not line.startswith(("open(","openat(","openat2(")):
            continue
        m=re.search(r'"([^"]*)".*? = (-?\d+)',line)
        if m is None:
            assert " = -1 " in line
            continue
        name,fd=m.groups()
        if int(fd)<0:
            denied+=1
            probe=probe or ('/dev/null' in name and "EACCES" in line)
            continue
        if not name.startswith(("/","data/","model/")):
            continue
        file=Path(ast.literal_eval('b"'+name+'"').decode())
        if not file.is_absolute():
            file=V/file
        file=Path(os.path.normpath(file))
        if file.is_relative_to(O.parents[1]):
            assert file.is_relative_to(O) or file.is_relative_to(V)
        if file.is_relative_to(D) or file.is_relative_to(V/"model"):
            hits.append((str(file.relative_to(V)),"O_WRONLY" in line))
    return hits,denied,probe


def verify_trace(tag,pid,allowed):
    group="numerical" if tag.endswith(".blind") else ("pilot" if tag.startswith("full_base.") else "batch")
    log=R/(group+'.trace.'+str(pid))
    hits,denied,probe=clinical(log)
    assert hits==allowed and probe,(tag,pid,hits,allowed)
    return denied


def verify_mode(key,kind):
    filename=key+'.'+kind
    rows=list(decode_records(R/(filename+'.jsonl')))
    assert len(rows)==(36 if kind=='run' else 2)
    out=[]
    for row in rows:
        allowed=[(a,False) for a in row["files"]]+[(row["file_out"],True)]
        denied=verify_trace(filename,row["pid"],allowed)
        assert row["seccomp"]
        out.append(dict(task=row['task'],stage=row['kind'],pid=row['pid'],read='|'.join(row['files']),
                        write=row['file_out'],input_hash='|'.join(row['sha_in']),output_hash=row['sha_out'],
                        denied_or_missing=denied,seconds=row['seconds'],seccomp=True))

    return out


def other_traces(name,children):
    confirmations=0
    traces=list(R.glob(name+'.trace.*'))
    assert len(traces)>len(children)
    for path in traces:
        if int(path.suffix[1:]) not in children:
            hits=clinical(path)[0]
            # 仅独立的置乱核验器可在此阶段读取真值，计算进程均按 PID 另审。
            if hits:
                assert name in ("pilot","batch")
                assert hits==[("data/private/r42_0.csv",False),("data/private/actual.csv",False)]*2
                confirmations+=1
    assert confirmations=={"pilot":1,"batch":5,"numerical":0}[name]


def confirm_shuffle():
    f=D/"private"/"r42_0.csv"
    other=D/"private"/"actual.csv"
    row=PLAN.loc["r42_0"]
    assert sha(f)==row.control and sha(other)==row.held
    a,b=[pd.read_csv(z,float_precision="round_trip") for z in [f,other]]
    pd.testing.assert_frame_equal(a.drop(columns='MTX'),b.drop(columns='MTX'),check_exact=True)
    np.testing.assert_array_equal(np.sort(a.MTX),np.sort(b.MTX))
    assert (a.MTX!=b.MTX).sum()>0
    print(json.dumps(dict(original=row.held,permuted=row.control,changed=int((a.MTX!=b.MTX).sum()))))


def training(pilot):
    keys=['full_base'] if pilot else [p+"_"+a for p in PROFILES for a in ARMS]
    records=[]
    for k in keys:
        for mode in ("run","control"):
            records.extend(verify_mode(k,mode))
    other_traces("pilot",[e["pid"] for e in records if e["task"].startswith("full_base_")])
    if not pilot:
        other_traces("batch",[e["pid"] for e in records if not e["task"].startswith("full_base_")])
        frame=pd.DataFrame(records)
        assert len(frame)==38*len(keys) and frame.groupby("task").stage.nunique().eq(2).all()
        frame.to_csv(O/"访问记录.csv",index=False,mode="x")
        adapt=[dict(task=r["task"],**r["adapt"]) for key in keys if key.endswith("_X")
               for r in decode_records(R/(key+".run.jsonl")) if r["kind"]=="fit"]
        assert len(adapt)==36
        pd.DataFrame(adapt).to_csv(O/"增量诊断.csv",index=False,mode="x")
        controls=[]
        for k in keys:
            check=json.loads((R/(k+".shuffle.json")).read_text())
            assert check['changed']>0 and check['permuted']==PLAN.loc['r42_0','control']
            rows={x['kind']:x for x in decode_records(R/(k+".control.jsonl"))}
            orig={x['kind']:x for x in decode_records(R/(k+".run.jsonl")) if x["task"]==k+"_r42_0"}
            for j in ['scaler','initial','state']:
                assert rows['fit'][j]==orig['fit'][j]
            assert rows['infer']['sha_out']==orig['infer']['sha_out']
            controls.append(dict(task=k+'_r42_0',**check,initial=True,state=True,scaler=True,point_and_interval=True))
        pd.DataFrame(controls).to_csv(O/"负控.csv",index=False,mode="x")
    print("ACCESS PASS",len(records))


def blind(lock):
    table=pd.read_csv(O/"预测冻结.csv",index_col='tag')
    assert sha(O/"预测冻结.csv")==lock
    out=[]
    for profile in PROFILES:
        for a in ARMS:
            prefix=profile+'_'+a+'.blind'
            jobs=list(decode_records(R/(prefix+'.jsonl')))
            for row in jobs:
                key=row['task']
                actual=table.loc[key]
                assert row['weights']==actual.weights and row['query']==actual.query and row['n']==actual.n
                verify_trace(prefix,row['pid'],[(f"data/{profile}/{row['fold']}.query.csv",False),
                                                (f"model/{key}.pt",False)])
                out.append(row)
    other_traces('numerical',[z['pid'] for z in out])
    df=pd.DataFrame(out)
    assert len(df)==df.task.nunique()==18*len(ARMS)*len(PROFILES)
    assert not df.task.str.endswith('control').any()
    df.to_csv(O/'盲诊断.csv',index=False,mode='x',na_rep='NA')
    print("BLIND PASS",len(df))


def review():
    records=[]
    for tag in ['prepare','support','anchor','compare','verify','transport']:
        paths=list(R.glob(tag+'.trace.*'))
        assert paths
        reads=set()
        for p in paths:
            for a,w in clinical(p)[0]:
                if not w:
                    reads.add(a)
        if tag=='prepare':
            assert "data/tran_nn.csv" in reads
            assert all('model/' not in a for a in reads)
        elif tag=='support':
            assert reads=={f'data/full/{fold}.{role}.csv' for fold in PLAN.index for role in ('fit','query')}
        else:
            assert reads and all(a.startswith(('data/private/','data/pred/')) for a in reads)
        records.append(dict(stage=tag,unique_inputs=len(reads),
                       paths_sha=hashlib.sha256('\n'.join(sorted(reads)).encode()).hexdigest()))
    pd.DataFrame(records).to_csv(O/"评价访问.csv",mode="x",index=False)
    print("STAGES PASS")


if __name__=='__main__':
    assert __debug__
    mode=sys.argv[1]
    if mode=='shuffle':
        confirm_shuffle()
    elif mode in ('base','all'):
        training(mode=='base')
    elif mode=='blind':
        blind(sys.argv[2])
    elif mode=='review':
        review()
    else:
        raise ValueError(mode)
