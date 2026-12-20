"""Patient-subset risk. From v28 after review.py --cache. No external labels."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
sys.path.insert(0,str(Path.cwd()))
from data_process import load_and_clean_data
from model import ResidualCalibrator
from predict import predict_test
from unittest.mock import patch
import predict


def data(d,i):
    with np.load(Path(__file__).parent/f"dev{i}.npz") as a:
        tr=d.iloc[a["a"]]
        x=pd.DataFrame(a["x"],columns=a["cols"])
        v=pd.DataFrame(a["v"],columns=a["cols"])
        return tr,a["b"],x,v,a["p"],a["q"]


def subsets(y,ids,draws=4096):
    _,j=np.unique(ids,return_inverse=True)
    count=np.bincount(j)
    r=np.random.default_rng(42)
    ix=np.stack([r.choice(len(count),min(76,len(count)),replace=False) for _ in range(draws)])
    n,s,q=[np.bincount(j,weights=t)[ix].sum(1) for t in (np.ones_like(y),y,y*y)]
    return j,ix,q-s*s/n


def original(tr,x,v,p,q):
    c=ResidualCalibrator().fit(x,np.log(tr.MTX.to_numpy()/p),tr.ID2,tr.group_id)
    with patch.object(predict,"residual_inputs",return_value=(v,q)):
        return predict_test(None,c,v)


def fold(job):
    d,i=job
    tr,b,x,v,p,q=data(d,i)
    y=tr.MTX.to_numpy()
    base=original(tr,x,v,p,q)
    out={"v28":base}
    e=x.TAD.to_numpy()<=21
    h=v.TAD.to_numpy()<=21
    j,ix,sst=subsets(y,tr.ID2)
    a=np.bincount(ix.ravel(),weights=np.repeat(1/sst,ix.shape[1]))[j]
    if i==0:
        print("training relative weight",np.quantile(a/a.mean(),[0,.1,.5,.9,1]))
    for kind in ("log","ratio"):
        ratio=(y[e]/p[e]).clip(np.exp(-1.6),np.exp(1.6))
        for power in (0.,.5,1.):
            wt=(a[e]*p[e]**2)**power
            target=np.log(ratio) if kind=="log" else ratio
            m=HistGradientBoostingRegressor(loss="squared_error",max_leaf_nodes=8,
                max_iter=80,learning_rate=.06,l2_regularization=8,early_stopping=False,random_state=42)
            m.fit(x.loc[e],target,sample_weight=wt/wt.mean())
            k=m.predict(v.loc[h])
            pred=base.copy()
            pred[h]=q[h]*(np.exp(k+.15) if kind=="log" else np.maximum(k,.05))
            out[kind,power]=pred
    return b,out


def report(d,scores):
    y,t=d.MTX.to_numpy(),d.TAD.to_numpy()
    j,ix,sst=subsets(y,d.ID2,5000)
    for key in scores[0][1]:
        v=np.empty(len(y))
        for b,p in scores:
            v[b]=p[key]
        f=v/y
        r=1-np.bincount(j,weights=(v-y)**2)[ix].sum(1)/sst
        print(key,*(round(float(a),6) for a in [r2_score(y,v),np.mean(r),np.percentile(r,10),
             100*np.mean((f>.5)&(f<2)),100*np.mean(abs(f-1)),r2_score(y[t>6],v[t>6])]))


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    for b,out in scores:
        t=d.TAD.to_numpy()[b]
        for key,p in list(out.items())[1:]:
            for name,g in [("all",1.),("mid",np.clip((t-4)/3,0,1)*np.clip((20-t)/4,0,1))]:
                out[key,name]=out["v28"]+.5*g*(p-out["v28"])
    report(d,scores)
