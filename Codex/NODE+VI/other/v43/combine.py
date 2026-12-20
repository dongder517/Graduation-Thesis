"""Run from v42. Candidate groups and held-out prediction use no test data."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"v41"),str(ROOT/"v42")]
from history import (data,np,pd,patch,predict,load_and_clean_data,ResidualCalibrator,
                     report,ProcessPoolExecutor,history)
from marginal import correction,split_and_normalize
from sklearn.base import clone


def design(job):
    d,i,hist=job
    tr,b,x,v,p,q=data(d,i)
    a=d.index.get_indexer(tr.index)
    f,g=split_and_normalize(tr,d.iloc[b].drop(columns="MTX"))
    e=x.TAD.to_numpy()<=21
    t=v.TAD.to_numpy()
    h=t<=21
    u=p.copy()
    l=q.copy()
    u[e]*=correction(f)["all","geo"][e]**.25
    l[h]*=correction(g)["all","geo"][h]**.25
    y=tr.MTX.to_numpy()
    r=np.log(y/p)
    c=ResidualCalibrator().fit(x.assign(alt=u),r,tr.ID2,tr.group_id,y)
    with patch.object(predict,"residual_inputs",return_value=(v.assign(alt=l),q)):
        base=predict.predict_test(None,c,v)
    return tr,a,b,x,v,p,q,e,h,t,c,base


def fold(job):
    d,i,hist=job
    tr,a,b,x,v,p,q,e,h,t,c,base=design(job)
    y=tr.MTX.to_numpy()
    r=np.log(y/p)
    out={"v42":base}
    wt=[None,c.weights(tr.ID2,.5)[e],c.weights(tr.ID2[e],.5)]
    gate=np.clip((t-4)/3,0,1)
    for name,cols in [("dose",["dose_change","interval","effort","dose_max"]),
                      ("renal",["Cr_change","CLCR_change","BUN_change","cr_min"]),
                      ("interval",["interval"]),("amount",["dose_change","dose_max"])]:
        z=x.assign(**{k:hist[k].to_numpy()[a] for k in cols})
        w=v.assign(**{k:hist[k].to_numpy()[b] for k in cols})
        for m,weights in zip(c.models[:3],wt):
            m.fit(z.loc[e],r[e].clip(-3,3),sample_weight=None if weights is None else weights/weights.mean())
        other=base.copy()
        other[h]=q[h]*c.predict(w.loc[h])
        out[name]=base+gate*(other-base)
        out[name,"half"]=(base+out[name])/2
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    hist=history(d)
    with ProcessPoolExecutor(4) as pool:
        scores=list(pool.map(fold,[(d,i,hist) for i in range(5)]))
    report(d,scores)
