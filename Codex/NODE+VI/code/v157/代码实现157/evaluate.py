"""独立评价器。无训练、推理、旧版数据及仓库检索接口。"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

V=Path(__file__).resolve().parent
D=V/"data"
O=V.parents[2]/"other/v157"
PLAN=pd.read_csv(O/"分折.csv",index_col="fold")
SETS=["r42","r43","r44","t"]
PROFILES=["full","reduced"]
ARMS=["base","D","X","N"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_records(log):
    """并发日志中两个完整 JSON 之间的换行可滞后。逐对象解码，任何残缺立即失败。"""
    remaining=log.read_text().lstrip()
    decoder=json.JSONDecoder()
    while remaining:
        obj,end=decoder.raw_decode(remaining)
        yield obj
        remaining=remaining[end:].lstrip()


def seal():
    names=[c+"_N" for c in PROFILES]
    bundles=[]
    for key in names:
        profile,arm=key.split("_")
        jobs={}
        for kind in ("run","control"):
            log=O/"runtime"/(key+"."+kind+".jsonl")
            for entry in decode_records(log):
                job=(entry["task"],entry["kind"])
                assert job not in jobs and entry["seccomp"]
                jobs[job]=entry
        assert len(jobs)==38
        for fold in [*PLAN.index,"r42_0_control"]:
            name=key+"_"+fold
            row=PLAN.loc[fold.removesuffix("_control")]
            a,b=[jobs[name,k] for k in ("fit","infer")]
            assert a["n"]==row.train_n and b["n"]==row.val_n
            assert a["seed"]==b["seed"]==row.seed
            assert a["sha_in"]==[row[profile+"_fit"]]
            assert b["sha_in"]==[row[profile+"_query"],a["sha_out"]] and b["query_tests"]
            assert a["file_out"]==f"model/{name}.pt" and b["file_out"]==f"data/pred/{name}.npy"
            assert a["sha_out"]==sha(V/a["file_out"])
            assert b["sha_out"]==sha(V/b["file_out"])
            assert a["fixed_verified"] and b["am_gm"] and b["noise"]>0
            assert b["structure"] and min(b["early_sd"],b["cl_sd"])>0
            if fold.endswith("_control"):
                other=key+"_r42_0"
                for k in ("initial","state","scaler"):
                    assert a[k]==jobs[other,"fit"][k]
                assert b["sha_out"]==jobs[other,"infer"]["sha_out"]
            bundles.append(dict(tag=name,fit_pid=a["pid"],infer_pid=b["pid"],seed=a["seed"],
                                n=b["n"],state=a["state"],scaler=a["scaler"],
                                weights=a["sha_out"],prediction=b["sha_out"],initial=a["initial"],
                                held=row.held,obs=row.query_obs,query=row[profile+"_query"],
                                sigma=b["noise"],early_sd=b["early_sd"],cl_sd=b.get("cl_sd"),
                                fixed=a["fixed_verified"],am_gm=b["am_gm"],structure=b["structure"]))
    ref = O/"reference.csv"
    assert sha(ref) == "75ff57c19ff7cd97b9b90afd157bb4757773c859f27c203847beca724dadb449"
    original=pd.read_csv(ref, float_precision="round_trip")
    assert len(original)==114 and original.tag.is_unique
    for r in original.itertuples():
        profile, arm, fold = r.tag.split("_",2)
        assert arm in ARMS[:3]
        item=PLAN.loc[fold.removesuffix("_control")]
        assert (r.obs,r.query,r.held,r.seed)==(item.query_obs,item[profile+"_query"],item.held,item.seed)
        assert r.prediction==sha(D/"pred"/(r.tag+".npy"))
        assert r.weights==sha(V/"model"/(r.tag+".pt"))
    table=pd.concat([original,pd.DataFrame(bundles)],ignore_index=True)
    assert table.tag.is_unique and len(table)==152
    groups=table.groupby(table.tag.str.replace("_(base|D|X|N)_","_",regex=True))
    assert groups.size().eq(4).all() and len(groups)==38
    assert groups[["initial","scaler","seed","obs","query","held"]].nunique().eq(1).all().all()
    match=table.set_index("tag")
    reduced=[tag for tag in match.index if tag.startswith("reduced_N_")]
    assert len(reduced)==19
    for tag in reduced:
        for field in ("initial","scaler","state","prediction"):
            assert match.loc[tag,field]==match.loc[tag.replace("_N_","_D_"),field]
    table.to_csv(O/"预测冻结.csv",index=False,mode="x")


def calculate_clinical_metrics(y,p,w=None):
    assert y.shape==p.shape and y.ndim==1 and np.isfinite(y).all() and np.isfinite(p).all()
    assert (y>0).all() and (p>0).all()
    if w is None:
        w=np.ones(len(p))
    assert len(y) and np.all(w>0)
    e=p-y
    sse=w@(e*e)
    sst=w@((y-np.average(y,weights=w))**2)
    ratio=p/y
    if (w==w[0]).all():
        med=np.median(ratio)
    else:
        ix=ratio.argsort()
        med=ratio[ix[np.searchsorted(w[ix].cumsum(),w.sum()/2)]]
    return dict(R2=1-sse/sst if len(y)>=2 and sst>0 and y.max()>y.min() else np.nan,
                H=100*np.average((ratio>.5)&(ratio<2),weights=w),
                MAPE=100*np.average(abs(e)/y,weights=w),SSE=sse,SST=sst,RMSE=np.sqrt(sse/w.sum()),
                bias=np.average(e,weights=w),median_ratio=med)


def load(prefix,group,lock):
    frames=[]
    for fold,row in PLAN[PLAN.index.str.startswith(group)].iterrows():
        path=D/"private"/(fold+".csv")
        assert sha(path)==row.held
        f=pd.read_csv(path,float_precision="round_trip")
        assert hashlib.sha256(f.obs.to_numpy("<i8").tobytes()).hexdigest()==row.query_obs
        tag=prefix+"_"+fold
        path=D/"pred"/(tag+".npy")
        assert sha(path)==lock.loc[tag,"prediction"]
        pred=np.load(path,allow_pickle=False)
        assert row.held==lock.loc[tag,"held"] and row.query_obs==lock.loc[tag,"obs"]
        assert pred.shape==(row.val_n,3)==(len(f),3) and (pred[:,1]<pred[:,2]).all()
        assert np.isfinite(pred).all() and (pred>0).all()
        frames.append(f.assign(fold=fold,p=pred[:,0],lo=pred[:,1],hi=pred[:,2]))
    z=pd.concat(frames,ignore_index=True)
    assert z.obs.is_unique and z.groupby("patient").fold.nunique().max()==1
    assert (len(z),z.patient.nunique())==((3044,505) if group=="t" else (5478,675))
    return z


def anchors():
    lock=pd.read_csv(O/"预测冻结.csv",index_col="tag")
    f,t=[load("full_base",s,lock) for s in ("r42","t")]
    matched=f[f.obs.isin(t.obs)]
    assert len(matched)==3044 and t.TAD.eq(0).sum()==0 and f.TAD.eq(0).sum()==1
    rows=[]
    for name,g,target in zip(["random","forward","matched"],[f,t,matched],
                             [[.804538,55.1661,67.1498],[.648021,50.3285,70.2226],[.655468,50.4928,71.4723]]):
        m=calculate_clinical_metrics(g.MTX.to_numpy(),g.p.to_numpy())
        assert [round(m[k],d) for k,d in zip(["R2","H","MAPE"],[6,4,4])]==target,m
        rows.append(dict(sample=name,n=len(g),**m))
    pd.DataFrame(rows).to_csv(O/"基线复验.csv",index=False,mode="x")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("启用断言")
    {"anchors":anchors,"seal-all":seal}[sys.argv[1]]()
