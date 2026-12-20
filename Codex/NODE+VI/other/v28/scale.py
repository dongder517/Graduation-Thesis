"""Run in v27 with other/v26 development cache. No external prediction or labels."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v26")]
from mean import read, report
from data_process import load_and_clean_data
from predict import predict_test
from model import ResidualCalibrator
import torch
from model import DifferentiableTwoCompSolver
from data_process import create_inputs, split_and_normalize
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def reference(frame):
    _,_,clinical,segments,idx,tad=create_inputs(frame)
    clcr,alb,age=clinical.double().unbind(-1)
    cl=4.91*(clcr/98)**.49*(alb/40)**.35*(.89**(age>60).double())
    par=torch.tensor([1.,18.4,2.18,.063],dtype=torch.double).repeat(len(age),1)
    par[:,0]=cl
    return DifferentiableTwoCompSolver()(par.log()[:,None],segments.double(),idx,tad.double())[:,0].numpy()


def fold(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    ins=np.load(Path(__file__).resolve().parents[1]/"v26"/f"fold{i}.npz")["insample"]
    tr,va=split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    y=tr.MTX.to_numpy()
    r,s=reference(tr),reference(va)
    c=ResidualCalibrator().fit(x,np.log(y/p),tr.ID2,tr.group_id)
    import predict
    from unittest.mock import patch
    with patch.object(predict,"residual_inputs",return_value=(v,q)):
        base=predict_test(None,c,v)
    out={"v27":base}
    t=v.TAD.to_numpy()
    gate=np.clip((t-4)/3,0,1)*np.clip((20-t)/4,0,1)
    late=np.exp(.1*np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)-.6*np.clip((t-84)/24,0,1))
    out["v25"]=q*(c.predict(v)*(1-gate)+np.exp(c.ordered.predict(v,thread_count=1)+.13)*gate)*late
    for name,u in [("held",p),("fit",ins)]:
        for lam in (0.,.25,.5,1.):
            train=u*(r/u)**lam
            val=q*(s/q)**lam
            z=x.assign(log_pk=np.log(train))
            w=v.assign(log_pk=np.log(val))
            e=z.TAD.to_numpy()<=21
            for m,weight in zip(c.models[:3],[None,c.weights(tr.ID2,.5)[e],c.weights(tr.ID2[e],.5)]):
                m.fit(z.loc[e],np.log(y[e]/train[e]).clip(-3,3),sample_weight=None if weight is None else weight/weight.mean())
            out[name,lam]=np.where(t<=21,val*c.predict(w),base)
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    y,t=d.MTX.to_numpy(),d.TAD.to_numpy()
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(fold,[(d,i) for i in range(5)]))
    for k in results[0][1]:
        p=np.empty(len(y))
        for b,v in results:
            p[b]=v[k]
        print(k,end=" ")
        report(y,t,p)
        print("SSE by period",*(round(((y[h]-p[h])**2).sum(),2) for h in (t<=3,(t>3)&(t<=6),(t>6)&(t<=15),(t>15)&(t<=21),t>21)))
