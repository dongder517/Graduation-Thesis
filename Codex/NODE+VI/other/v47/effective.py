"""Cluster design effects on weights. Run from v46."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v44"))
from cdf import design,load_and_clean_data,ProcessPoolExecutor,report,np,pd


def fold(job):
    tr,b,x,v,p,q,e,h,t,c,base,raw,u,l=design(job)
    out={"v46":base}
    gate=np.clip((t-4)/3,0,1)
    z=u.drop(columns="alt").loc[e]
    w=l.drop(columns="alt").loc[h]
    old=q[h]*c.predict_peak(w,start=7)
    r=np.log(tr.MTX.to_numpy()[e]/p[e]).clip(-3,3)
    j=tr.ID2[e].reset_index(drop=True)
    n=j.groupby(j).transform("size").to_numpy()
    r0=r-r.mean()
    cross=r0*(pd.Series(r0).groupby(j).transform("sum").to_numpy()-r0)
    rho=cross.sum()/((n-1)*r0**2).sum()
    print(job[1],rho)
    total=tr.ID2.groupby(tr.ID2).transform("size").to_numpy()[e]
    for fraction in (.1,"moment",1.):
        k=rho if fraction=="moment" else fraction
        for scope in ("early","both"):
            for m,size in zip(c.models[8:],(total,n)):
                if scope=="early" and size is total:
                    a=total**-.5
                else:
                    a=1/(1+(size-1)*k)
                m.fit(z,r,sample_weight=a/a.mean())
            new=q[h]*c.predict_peak(w,start=7)
            pred=base.copy()
            pred[h]+=gate[h]*(new-old)
            out[fraction,scope]=pred
            out[fraction,scope,"blend"]=(pred+base)/2
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
