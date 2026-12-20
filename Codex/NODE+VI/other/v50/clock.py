"""From v49. Reconstruct both gates and derive the time scaled by CL."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v44"))
from cdf import (data, np, pd, predict, patch, load_and_clean_data, ResidualCalibrator,
                 report, ProcessPoolExecutor, correction, split_and_normalize,_cfg)


def fold(job):
    d,i=job
    tr,b,x,v,p,q=data(d,i)
    f,g=split_and_normalize(tr,d.iloc[b].drop(columns="MTX"))
    e=x.TAD.to_numpy()<=21
    t=v.TAD.to_numpy()
    h=t<=21
    def augmented(frame,z,w,use):
        alt=w.copy()
        alt[use]*=correction(frame)["all","geo"][use]**.25
        return z.assign(alt=alt,**{k:frame[k].to_numpy() for k in _cfg["history"][0]})
    u,l=augmented(f,x,p,e),augmented(g,v,q,h)
    y=tr.MTX.to_numpy()
    c=ResidualCalibrator().fit(u,np.log(y/p),tr.ID2,tr.group_id,y)
    with patch.object(predict,"residual_inputs",return_value=(l,q)):
        base=predict.predict_test(None,c,v)
    out={"v49":base}
    a=l.alt.to_numpy()[h]
    peak=a*c.predict_peak(v.loc[h].assign(log_pk=np.log(a)))
    hist=q[h]*c.predict_peak(l.drop(columns="alt").loc[h],start=7)
    center=q[h]*c.predict(v.loc[h])
    clip=lambda z:np.clip((z-4)/3,0,1)
    cl=(v.CLCR.to_numpy()[h]/98)**.49*(v.ALB.to_numpy()[h]/40)**.35*.89**(v.Age.to_numpy()[h]>60)
    plain=clip(t[h])
    for power in (0,.5,1):
        z=clip(t[h]*cl**power)
        for rule in ("direct","both","dose","peak"):
            pred=base.copy()
            u=plain if rule=="dose" else z
            w=plain if rule=="peak" else z
            first=peak if rule=="direct" else peak+u*(center-peak)
            pred[h]=first+w*(hist-first)
            if rule=="both" and not power:
                np.testing.assert_allclose(base,pred,rtol=1e-10)
            out[rule,power]=pred
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
