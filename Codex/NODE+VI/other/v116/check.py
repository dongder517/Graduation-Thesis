"""事后复核冻结结果。只用评价器映射、预测、冻结摘要及聚合报表，不加载模型。"""
from pathlib import Path
import csv
import sys
import hashlib
import numpy as np
import pandas as pd
from access import accesses

O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v116/代码实现116"
PLAN=pd.read_csv(O/"分折.csv",index_col="fold")
LOCK=pd.read_csv(O/"预测冻结.csv",index_col="tag")
KEY=["condition","scheme","fold","stratum","weight"]
MET=["R2","H","MAPE","SSE","SST","RMSE","bias","median_ratio"]


def check_opens(name,expected):
    bypid=accesses(O/"runtime"/(name+".log"))
    found=set()
    for files in bypid.values():
        for fn,w,ok in files:
            if not ok or w:
                continue
            p=Path(fn).resolve()
            if p.is_relative_to(V.parents[2]/"code"):
                assert p.is_relative_to(V)
            if p.is_relative_to(V/"data") or p.is_relative_to(V/"model"):
                found.add(str(p.relative_to(V)))
    assert found==expected
    print(name,"distinct inputs",len(found))


def check_traces():
    check_opens("split",{"data/tran_nn.csv"})
    for name,profiles,arms,folds in [
            ("anchors",["full"],["base"],[i for i in PLAN.index if i.startswith(("r42","t"))]),
            ("compare",["full","reduced"],["base","A","B"],PLAN.index),
            ("check",["full","reduced"],["base","A","B"],PLAN.index)]:
        paths={f"data/pred/{p}_{a}_{f}.npy" for a in arms for p in profiles for f in folds}
        check_opens(name,paths|{f"data/private/{f}.csv" for f in folds})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(c,s):
    groups=[]
    for f,r in PLAN.iterrows():
        if not f.startswith(s):
            continue
        path=V/"data/private"/(f+".csv")
        assert digest(path)==r.held
        with path.open() as source:
            rows=list(csv.DictReader(source))
        assert len(rows)==r.val_n
        obs=np.array([int(k["obs"]) for k in rows],dtype="<i8")
        assert hashlib.sha256(obs.tobytes()).hexdigest()==r.query_obs
        cols=[obs]+[np.array([float(k[key]) for k in rows]) for key in ("patient","MTX","TAD")]
        for arm in ["base","A","B"]:
            tag=c+"_"+arm+"_"+f
            path=V/"data/pred"/(tag+".npy")
            assert digest(path)==LOCK.loc[tag,"prediction"]
            cols.append(np.load(path,allow_pickle=False))
        groups.append(np.column_stack(cols))
    data=np.concatenate(groups)
    assert len(np.unique(data[:,0]))==len(data)==(3044 if s=="t" else 5478)
    assert np.isfinite(data).all() and (data[:,[2,4,5,6]]>0).all()
    return data.T


def direct(y,p,w=None):
    if w is None:
        w=np.ones_like(y)
    sq=np.sum(w*(p-y)**2)
    ss=np.sum(w*(y-np.average(y,weights=w))**2)
    ratio=p/y
    if np.ptp(w)==0:
        med=np.median(ratio)
    else:
        ix=np.argsort(ratio)
        med=ratio[ix[np.searchsorted(np.cumsum(w[ix]),np.sum(w)/2)]]
    return np.array([1-sq/ss,100*np.average((2*p>y)&(p<2*y),weights=w),
                     100*np.average(abs(y-p)/y,weights=w),sq,ss,np.sqrt(sq/w.sum()),
                     np.average(p-y,weights=w),med])


def verify():
    summary=pd.read_csv(O/"分层指标.csv").set_index(KEY+["arm"])
    intervals=pd.read_csv(O/"配对区间.csv").set_index(KEY+["contrast","metric"])
    assert summary.index.is_unique and intervals.index.is_unique
    assert summary.loc[summary.n<=1,"R2"].isna().all()
    assert summary.loc[summary.n==0,MET].isna().all().all()
    for c in ["full","reduced"]:
        for s in ["r42","r43","r44","t"]:
            _,pt,y,t,base,a,b=read(c,s)
            pid,ix,size=np.unique(pt,return_inverse=True,return_counts=True)
            for arm,p in zip(["base","A","B"],[base,a,b]):
                for weight,w in [("obs",None),("patient",1./size[ix])]:
                    row=summary.loc[(c,s,"pooled","all",weight,arm)]
                    np.testing.assert_allclose(row[MET].to_numpy(),direct(y,p,w),rtol=1e-10,atol=1e-10)
                mask=(t>6)&(t<=15)
                row=summary.loc[(c,s,"pooled","6_15","obs",arm)]
                np.testing.assert_allclose(row.SSE,np.sum((p[mask]-y[mask])**2),rtol=1e-10)
            if s not in ("r42","t"):
                continue
            # 独立复核，真实展开重复患者下的全部观测，直接重新计算统计量。
            rng=np.random.default_rng(20261226)
            rows=[np.flatnonzero(pt==u) for u in pid]
            changes=[]
            for i in range(5000):
                sample=rng.choice(len(pid),len(pid),replace=True)
                indices=np.concatenate([rows[j] for j in sample])
                truth=y[indices]
                changes.append(direct(truth,a[indices])-direct(truth,base[indices]))
            for j,k in enumerate(MET):
                row=intervals.loc[(c,s,"pooled","all","obs","A-base",k)]
                v=np.array(changes)[:,j]
                assert row.valid==np.isfinite(v).sum()==5000
                np.testing.assert_allclose([row.lower,row.upper],np.percentile(v,[2.5,97.5]),
                                           rtol=1e-8,atol=1e-8)
            print(c,s,"primary paired bootstrap PASS",flush=True)
    print("48 pooled checks and 24 time-window checks PASS")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("必须启用断言")
    if sys.argv[1:]==["--logs"]:
        check_traces()
    else:
        verify()
