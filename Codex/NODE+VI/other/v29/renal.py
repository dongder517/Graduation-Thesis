"""Run from v28. Patient-held-out development cache; fixed reference only."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v26")]
from mean import read, report
from data_process import load_and_clean_data, create_inputs, split_and_normalize
from model import ResidualCalibrator, DifferentiableTwoCompSolver
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch


def scale(frame, x, p, mode, body):
    _,_,clinical,segments,index,tad=create_inputs(frame)
    base=frame.drop_duplicates("group_id")
    clcr,alb,age=clinical.double().unbind(-1)
    s=torch.tensor(base.BSA2.to_numpy(),dtype=torch.double)
    if mode=="cap":
        clcr=clcr.clamp_max(140)
    if mode=="absolute":
        clcr=torch.tensor(base.eGFR1.to_numpy(),dtype=torch.double)*s/1.73
    if mode=="indexed":
        clcr=torch.tensor(base.eGFR1.to_numpy(),dtype=torch.double)
    values=torch.tensor([4.91,18.4,2.18,.063],dtype=torch.double).repeat(len(age),1)
    values[:,0]*=(clcr/98)**.49*(alb/40)**.35*(.89**(age>60).double())
    if body:
        values[:,1:]*=s[:,None]/1.97
    m=DifferentiableTwoCompSolver()(values.log()[:,None],segments.double(),index,tad.double())[:,0].numpy()
    r=p.copy()
    h=x.TAD.to_numpy()<=21
    r[h]*=(m[h]/r[h])**.5
    return x.assign(log_pk=np.log(r)),r


def fold(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr,va=split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    t=v.TAD.to_numpy()
    late=np.exp(.1*np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)-.6*np.clip((t-84)/24,0,1))
    out={}
    for mode in ("raw","cap","absolute","indexed"):
        for body in (False,True):
            z,u=scale(tr,x,p,mode,body)
            w,l=scale(va,v,q,mode,body)
            c=ResidualCalibrator().fit(z,np.log(tr.MTX.to_numpy()/u),tr.ID2,tr.group_id)
            out[mode,body]=l*c.predict(w)*late
    return b,out


def summarize(results,d):
    y,t=d.MTX.to_numpy(),d.TAD.to_numpy()
    for k in results[0][1]:
        p=np.empty(len(y))
        for b,v in results:
            p[b]=v[k]
        print(k,end=" ")
        report(y,t,p)
        print("SSE",*(round(((y[h]-p[h])**2).sum(),2) for h in (t<=3,(t>3)&(t<=6),(t>6)&(t<=15),(t>15)&(t<=21),t>21)))
        print("by fold",*(round(((y[b]-p[b])**2).sum()) for b,_ in results))


if __name__=="__main__":
    data,_=load_and_clean_data()
    with ProcessPoolExecutor(4) as pool:
        scores=list(pool.map(fold,[(data,i) for i in range(5)]))
    summarize(scores,data)
