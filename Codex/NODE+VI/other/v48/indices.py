"""Redundant and concordance indexes in the dose-history branch. Run from v47."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v44"))
from cdf import design,load_and_clean_data,ProcessPoolExecutor,report,np,pd


def add(z,kind):
    gfr=z.eGFR1*z.BSA2/1.73
    options={"renal":{"GFR":gfr,"GFR_ratio":gfr/z.CLCR,"BUN_Cr":z.BUN/z.Cr},
             "size":{"perkg":z.AMT_TOTAL/z.BW,"rate_area":z.rate/z.BSA2,"perCL":z.AMT_TOTAL/z.CLCR},
             "protein":{"ALB_frac":z.ALB/z.TP,"CrBW":z.Cr/z.BW,"HGB_RBC":z.HGB/z.RBC}}
    options["all"]={k:v for tab in options.values() for k,v in tab.items()}
    return z.assign(**options[kind])


def fold(job):
    tr,b,x,v,p,q,e,h,t,c,base,raw,u,l=design(job)
    out={"v47":base}
    gate=np.clip((t-4)/3,0,1)
    z=u.drop(columns="alt").loc[e]
    w=l.drop(columns="alt").loc[h]
    old=q[h]*c.predict_peak(w,start=7)
    r=np.log(tr.MTX.to_numpy()[e]/p[e]).clip(-3,3)
    weights=[None,c.weights(tr.ID2,.5)[e],c.weights(tr.ID2[e],.5),c.cluster_weights(tr.ID2[e],r)]
    for key in ("renal","size","protein","all"):
        a=add(z,key)
        assert np.isfinite(a).all().all()
        for m,weight in zip(c.models[7:],weights):
            m.fit(a,r,sample_weight=None if weight is None else weight/weight.mean())
        new=q[h]*c.predict_peak(add(w,key),start=7)
        pred=base.copy()
        pred[h]+=gate[h]*(new-old)
        out[key]=pred
        out[key,"blend"]=(pred+base)/2
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
