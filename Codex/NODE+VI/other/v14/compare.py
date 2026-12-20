"""Patient-perturbation diagnostics. Run from v13 implementation directory."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from main import SEED, load_and_clean_data, split_and_normalize, GroupKFold, report
from train import fit_model, set_seed
from predict import residual_inputs, predict_test
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor
from data_process import _cfg
import pandas as pd
import numpy as np


def compare(job):
    i,d,a,b=job
    tr,va,_=split_and_normalize(d.iloc[a],d.iloc[b],d.iloc[b])
    set_seed(SEED+i)
    m,c=fit_model(tr)
    x,p=residual_inputs(m,tr.drop(columns="MTX"))
    v,q=residual_inputs(m,va.drop(columns="MTX"))
    t=va.TAD.to_numpy()
    base=predict_test(m,c,va.drop(columns="MTX"))
    out={"v13":base}
    ratio=base/c.predict(v)
    residual=np.log(tr.MTX.to_numpy()/p).clip(-3,3)
    g,names=pd.factorize(tr.ID2)
    rng=np.random.default_rng(SEED)
    weights=rng.exponential(size=(8,len(names)))[:,g]
    e=x.TAD.to_numpy()<=21
    cfg=_cfg["residual"].copy()
    cfg.pop("offset")
    cfg.pop("boundary")
    for loss,leaf in [("absolute_error",10),("squared_error",6)]:
        cfg["max_leaf_nodes"]=leaf
        bag=[]
        for w in weights:
            f=np.zeros(len(va))
            for mask,query,key,power,shift in [(e,t<=21,tr.ID2,.5,.15),(~e,t>21,tr.group_id,1.,-.25)]:
                wt=(w*c.weights(key,power))[mask]
                h=HistGradientBoostingRegressor(loss=loss,random_state=SEED,early_stopping=False,**cfg)
                r=residual[mask]
                if loss=="squared_error":
                    r=r.clip(-1.5,1.5)
                h.fit(x.loc[mask],r,sample_weight=wt/wt.mean())
                f[query]=np.exp(h.predict(v.loc[query])+shift)
            bag.append(f*ratio)
        for size in (4,8):
            out[loss+str(size)]=np.mean(bag[:size],axis=0)
        out[loss+"sd"]=np.std(bag,axis=0)
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    jobs=[(i,d,a,b) for i,(a,b) in enumerate(GroupKFold(5,shuffle=True,random_state=SEED).split(d,groups=d.ID2))]
    with ProcessPoolExecutor(3) as pool:
        r=list(pool.map(compare,jobs))
    y=d.MTX.to_numpy()
    t=d.TAD.to_numpy()
    out={}
    for k in r[0][1]:
        p=np.empty(len(y))
        for b,z in r:
            p[b]=z[k]
        out[k]=p
        if k.endswith("sd"):
            print(k,"variance by time",[np.sum(p[m]**2) for m in (t<=6,(t>6)&(t<=15),t>15)])
            continue
        report(k,y,p)
        h=(t>6)&(t<=15)
        report("middle",y[h],p[h])
    for k in ("absolute_error8","squared_error8"):
        for w in (.5,1.):
            p=out["v13"]+w*np.clip((t-4)/3,0,1)*(out[k]-out["v13"])
            report(k+str(w),y,p)
