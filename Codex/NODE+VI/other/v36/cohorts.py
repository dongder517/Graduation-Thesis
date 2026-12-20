"""Run from v35, no test data in training processes. Sensitivity by first recorded infusion year."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from concurrent.futures import ProcessPoolExecutor
import model,predict,train,data_process
from unittest.mock import patch


def components(job):
    i,d,a,b=job
    train.set_seed(42+i)
    tr,va=data_process.split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    with patch.object(pd,"read_csv",side_effect=AssertionError("file access")):
        net=train.fit_base(tr)
        z,u=train.crossfit_inputs(d.iloc[a])
        w,l=predict.residual_inputs(net,va)
        y=tr.MTX.to_numpy()
        c=model.ResidualCalibrator().fit(z,np.log(y/u),tr.ID2,tr.group_id)
        with patch.object(predict,"residual_inputs",return_value=(w,l)):
            base=predict.predict_test(None,c,w)
    out={"v35":base}
    h=w.TAD.to_numpy()<=21
    t=w.TAD.to_numpy()[h]
    s=z.assign(pk_gfr=u)
    q=w.assign(pk_gfr=l)
    ref=model.ResidualCalibrator().fit(s,np.log(y/u),tr.ID2,tr.group_id)
    raw=l[h]*ref.predict(q.loc[h])
    alt=l[h]*c.predict(w.loc[h])
    smooth=l[h]*c.kernel.predict(w.loc[h])
    g=np.clip((t-6)/2,0,1)*np.clip((18-t)/3,0,1)
    for name,r in [("raw",raw),("alt",alt),("pair",(raw+alt)/2)]:
        for weight in (0.,.5,.85):
            cand=base.copy()
            cand[h]=r+weight*g*(smooth-r)
            out[name,weight]=cand
    return b,out


def show(d,scores):
    y=d.MTX.to_numpy()
    start=d.start.dt.year.groupby(d.ID2).transform("min").to_numpy()
    masks=[start<=2018,(start>=2019)&(start<=2021),start>=2022]
    t=d.TAD.to_numpy()
    print("Cohorts",[(d.ID2[m].nunique(),m.sum(),(m&(t<=6)).sum()) for m in masks])
    for k in scores[0][1]:
        p=np.empty(len(y))
        for b,v in scores:
            p[b]=v[k]
        f=p/y
        print(k, *(round(float(z),6) for z in [r2_score(y,p),100*((f>.5)&(f<2)).mean(),
               100*np.abs(f-1).mean()]+[r2_score(y[m],p[m]) for m in masks]+[
               r2_score(y[m],p[m]) for m in [(t>6)&(t<=15),t>6]]))


if __name__=="__main__":
    dev,_=data_process.load_and_clean_data()
    kfold=GroupKFold(5,shuffle=True,random_state=42)
    jobs=[(i,dev,a,b) for i,(a,b) in enumerate(kfold.split(dev,groups=dev.ID2))]
    with ProcessPoolExecutor(4) as pool:
        scores=list(pool.map(components,jobs))
    show(dev,scores)
