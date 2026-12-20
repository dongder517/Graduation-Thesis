"""Run in v26 with other/v26 development cache. No external prediction or labels."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v26")]
from mean import read, report
from data_process import load_and_clean_data
from predict import predict_test
from model import ResidualCalibrator
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ProcessPoolExecutor
import numpy as np

COMMON=["Cr","BUN","Age","ALB","HCT","eGFR1","Gender","BW","duration_TOTAL","dose_bsa","fraction","cr_ratio","course","dose_ratio","AST","NEUT","TP","BMI","hour"]


def features(x,mode):
    base=np.log(x.AMT_TOTAL.to_numpy()/25)-.25*(x.TAD+.5*x.duration_TOTAL).to_numpy()
    p=x.log_pk.to_numpy()
    ref=base if mode=="dose" else p if mode=="prior" else (base+p)/2
    z=x[COMMON].astype(float).copy()
    for k in ("Cr","BUN","AST","BW","course","NEUT"):
        z[k]=np.log(z[k].clip(lower=.01))
    t=x.TAD.to_numpy()
    z["diff"]=p-base
    z["t"]=t
    z["before6"]=np.maximum(6-t,0)
    z["after12"]=np.maximum(t-12,0)
    return z,ref


def estimate(x,y,v,mode,reg,robust):
    tr,ref=features(x,mode)
    va,off=features(v,mode)
    scaler=StandardScaler().fit(tr)
    def design(d):
        z=scaler.transform(d).clip(-3,3)
        t=d.t.to_numpy()
        return np.column_stack([np.ones(len(d)),z,z[:,:len(COMMON)]*((t-9)/6)[:,None]])
    a,b=design(tr),design(va)
    target=(np.log(y)-ref).clip(-1.6,1.6)
    penalty=np.eye(a.shape[1])*reg
    penalty[0,0]=0
    penalty[len(COMMON)+1:len(COMMON)+5,len(COMMON)+1:len(COMMON)+5]*=.1
    w=np.ones(len(a))
    for _ in range(10 if robust else 1):
        coef=np.linalg.solve((a.T*w)@a+penalty,a.T@(w*target))
        w=np.minimum(1,.5/np.maximum(np.abs(target-a@coef),1e-9))
    return np.exp(off+b@coef+.13)


def fold(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr=d.iloc[a].reset_index(drop=True)
    c=ResidualCalibrator().fit(x,np.log(tr.MTX.to_numpy()/p),tr.ID2,tr.group_id)
    import predict
    from unittest.mock import patch
    with patch.object(predict,"residual_inputs",return_value=(v,q)):
        base=predict_test(None,c,v)
    out={"v26":base}
    mask=x.TAD.to_numpy()<=18
    sel=v.TAD.to_numpy()<=18
    for mode in ("dose","prior","mix"):
        for reg in (100.,500.):
            for robust in (False,True):
                r=estimate(x.loc[mask],tr.MTX.to_numpy()[mask],v.loc[sel],mode,reg,robust)
                alt=base.copy()
                alt[sel]=r
                out[mode,reg,robust]=alt
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    y,t=d.MTX.to_numpy(),d.TAD.to_numpy()
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(fold,[(d,i) for i in range(5)]))
    for k in results[0][1]:
        p=np.empty(len(y))
        for b,v in results:
            p[b]=v[k]
        if k=="v26":
            base=p
            report(y,t,base)
            for lo,hi in [(-1,3),(3,6),(6,15),(15,21),(21,84),(84,999)]:
                m=(t>lo)&(t<=hi)
                print(lo,hi,m.sum(),d.ID2[m].nunique(),round(((p[m]-y[m])**2).sum(),2),round(np.mean(np.log(y[m]/p[m])),4))
            continue
        for gate in ("early","all"):
            g=np.clip((8-t)/2,0,1) if gate=="early" else np.clip((18-t)/3,0,1)
            print(k,gate,end=" ")
            report(y,t,base+g*.5*(p-base))
        for power in (.25, .5):
            g=np.clip((t-3)/2,0,1)*np.clip((18-t)/3,0,1)
            print(k,"middle",power,end=" ")
            report(y,t,base+g*power*(p-base))
