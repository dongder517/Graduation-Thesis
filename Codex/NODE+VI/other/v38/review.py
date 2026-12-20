"""Run in NODE+VI. Original models only, no fitting after fetching fixed test labels."""
from pathlib import Path
import sys
import importlib
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

HERE=Path(__file__).resolve().parent
VERSIONS=(28,37,8)


def modules(v):
    sys.path.insert(0,str(HERE.parents[1]/"code"/f"v{v}"/f"代码实现{v}"))
    for name in ("data_process","model","train","predict","evaluate"):
        sys.modules.pop(name,None)
    try:
        return [importlib.import_module(n) for n in ("data_process","train","predict")]
    finally:
        sys.path.pop(0)


def fold(job):
    v,i,d,tst,a,b=job
    dp,tr,pr=modules(v)
    tr.set_seed(42+i)
    with patch.object(pd,"read_csv",side_effect=AssertionError("fold accessed CSV")):
        f,g,h=dp.split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"),tst)
        assert not set(f.ID2)&(set(g.ID2)|set(h.ID2))
        if v==8:
            m,c=tr.fit_model(f)
        else:
            m=tr.fit_base(f)
            x,p=tr.crossfit_inputs(d.iloc[a])
            c=tr.ResidualCalibrator().fit(x,np.log(f.MTX.to_numpy()/p),f.ID2,f.group_id)
            if v==28 and "--cache" in sys.argv:
                z,q=pr.residual_inputs(m,g)
                np.savez(HERE/f"dev{i}.npz",a=a,b=b,x=x.to_numpy(),v=z.to_numpy(),
                         p=p,q=q,cols=x.columns.to_numpy(str))
        def stages(frame):
            assert not {"MTX","7-OH MTX"}&set(frame)
            raw=pr.predict_base(m,dp.create_inputs(frame)).numpy()
            z,q=pr.residual_inputs(m,frame)
            return np.stack([raw,q,q*c.predict(z),pr.predict_test(m,c,frame)])
        print("finished",v,i,flush=True)
        return v,b,stages(g),stages(h)


def analyze(frame,y,outputs):
    t=frame.TAD.to_numpy()
    _,g=np.unique(frame.ID2,return_inverse=True)
    n=np.bincount(g)
    ss=np.bincount(g,weights=y)
    sq=np.bincount(g,weights=y*y)
    rng=np.random.default_rng(42)
    ix=rng.integers(len(n),size=(5000,len(n)))
    tot=sq[ix].sum(1)-ss[ix].sum(1)**2/n[ix].sum(1)
    print("n,patients,mean,variance,SST",len(y),len(n),y.mean(),y.var(),y.var()*len(y))
    masks=[t<=6,(t>6)&(t<=15),(t>15)&(t<=21),t>21]
    print("window n/SST fraction",[(int(h.sum()),round(((y[h]-y.mean())**2).sum()/(y.var()*len(y)),4)) for h in masks])
    for v,arr in outputs.items():
        p=arr[-1]
        f=p/y
        print(v,"stages",np.round([r2_score(y,s) for s in arr],6),"RMSE, hits, MAPE",
              np.sqrt(np.mean((p-y)**2)),np.sum((f>.5)&(f<2)),100*np.mean(abs(f-1)))
        print("SSE by time",np.round([np.sum((p[h]-y[h])**2) for h in masks],2))
        print("R2 >6",r2_score(y[t>6],p[t>6]))
        if v!=28:
            r=outputs[28][-1]
            delta=np.bincount(g,weights=(p-y)**2-(r-y)**2)
            print("v28 gain vs",v,delta.sum(),"better pts",np.sum(delta>0),"largest",delta.max(),
                  "paired R2 CI",np.quantile(delta[ix].sum(1)/tot,[.025,.975]))
    sse=np.bincount(g,weights=(outputs[28][-1]-y)**2)
    print("R2 v28 cluster CI",np.quantile(1-sse[ix].sum(1)/tot,[.025,.975]))
    if len(n)>76:
        jobs=np.stack([rng.choice(len(n),76,replace=False) for _ in range(5000)])
        small=np.bincount(g,weights=masks[0])[jobs].sum(1)<=3
        val=1-sse[jobs].sum(1)/(sq[jobs].sum(1)-ss[jobs].sum(1)**2/n[jobs].sum(1))
        for m in [np.ones(len(jobs),bool),small]:
            print("76-person subset",m.sum(),np.quantile(val[m],[.1,.5,.9]),np.mean(val[m]>=.8))


if __name__=="__main__":
    dp,_,_=modules(28)
    d,t=dp.load_and_clean_data()
    assert set(d.ID2).isdisjoint(t.ID2) and "MTX" not in t
    splits=list(GroupKFold(5,shuffle=True,random_state=42).split(d,groups=d.ID2))
    jobs=[(v,i,d,t,a,b) for v in VERSIONS for i,(a,b) in enumerate(splits)]
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(fold,jobs))
    dev,ext={},{}
    for v in VERSIONS:
        oof=np.full((4,len(d)),np.nan)
        preds=[]
        for j,b,u,w in results:
            if j==v:
                oof[:,b]=u
                preds.append(w)
        assert np.isfinite(oof).all() and len(preds)==5
        dev[v]=oof
        ext[v]=np.mean(preds,axis=0)
    analyze(d,d.MTX.to_numpy(),dev)
    y=dp.observation_targets(t.index)
    analyze(t,y,ext)
