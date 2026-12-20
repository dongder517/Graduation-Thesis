"""Run from v25 after development.py --cache. Development OOF scores only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from model import ResidualCalibrator
from data_process import load_and_clean_data
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent


def read(i):
    arr=np.load(HERE/f"fold{i}.npz")
    return (arr["a"],arr["b"],pd.DataFrame(arr["x"],columns=arr["cols"]),
            pd.DataFrame(arr["valid"],columns=arr["cols"]),arr["p"],arr["q"])


def fold(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr=d.iloc[a].reset_index(drop=True)
    r=np.log(tr.MTX.to_numpy()/p)
    c=ResidualCalibrator().fit(x,r,tr.ID2,tr.group_id)
    pred=c.predict(v)*q
    t=v.TAD.to_numpy()
    gate=np.clip((t-4)/3,0,1)*np.clip((20-t)/4,0,1)
    mid=np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)
    tail=np.clip((t-84)/24,0,1)
    late=np.exp(.1*mid-.6*tail)
    ordered=pred+gate*(q*np.exp(c.ordered.predict(v,thread_count=1)+.13)-pred)
    out={"v25":ordered*late,"hist":pred*late}
    e=x.TAD.to_numpy()<=21
    h=t<=21
    w=c.weights(tr.ID2,.5)[e]
    for loss in ("poisson","gamma","squared_error"):
        for clip in (1.,1.6):
            target=np.exp(r[e].clip(-clip,clip))
            for power in (0.,1.):
                wt=w*(np.clip(p[e],3,100)/30)**power
                model=HistGradientBoostingRegressor(loss=loss,learning_rate=.06,max_iter=80,
                    max_leaf_nodes=8,l2_regularization=8,early_stopping=False,random_state=42)
                model.fit(x.loc[e],target,sample_weight=wt/wt.mean())
                alt=pred.copy()
                alt[h]=q[h]*model.predict(v.loc[h])
                out[loss,clip,power]=alt*late
    return b,out


def report(y,t,p):
    r=p/y
    print(*(round(float(z),6) for z in [r2_score(y,p),100*np.mean((r>.5)&(r<2)),100*np.mean(abs(r-1))]+[
        r2_score(y[h],p[h]) for h in [(t>=3)&(t<=18),(t>6)&(t<=15)]]))


if __name__=="__main__":
    d,_=load_and_clean_data()
    y,t=d.MTX.to_numpy(),d.TAD.to_numpy()
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(fold,[(d,i) for i in range(5)]))
    out={}
    for k in results[0][1]:
        p=np.empty(len(d))
        for b,v in results:
            p[b]=v[k]
        out[k]=p
        print(k,end=" ")
        report(y,t,p)
        if isinstance(k,tuple):
            print("half",end=" ")
            report(y,t,.5*(out["v25"]+p))
    gate=np.clip((t-6)/2,0,1)*np.clip((20-t)/4,0,1)
    for key,p in out.items():
        if isinstance(key,tuple):
            print("taper",key,end=" ")
            report(y,t,out["v25"]+.5*gate*(p-out["v25"]))
