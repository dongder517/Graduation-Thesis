"""Measure different consequences of signed updates. Run from v60."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v60"))
from strata import (np,pd,load,stats,ProcessPoolExecutor,ensembles,integrate,worst,pieces)


def exposure(p,q):
    a,c=np.quantile(p["mean"],[.5,.9])
    return np.clip((q["mean"].to_numpy()-a)/(c-a),0,1)


def fold(job):
    b,x,v,y,base,patient,p,q,w,prop,z=pieces(*job)
    h=exposure(p,q)
    delta=(prop+z)/2-base
    out={"v49":base,"v60":base+w*h*delta}
    for name,amount in [("higher",np.ones_like(h)),("lower",np.ones_like(h)),
                        ("renal",np.clip(v.cr_ratio.to_numpy()-1,0,.3)/.3)]:
        for power in [0,.25,.5,.75,1.]:
            for label,g in [("population",w),("selected",w*h)]:
                high=np.where(delta>=0,1.,power)
                low=np.where(delta<=0,1.,power)
                a=high if name=="higher" else low if name=="lower" else amount*high+(1-amount)*low
                out[name,power,label]=base+g*a*delta
    return b,out


if __name__=="__main__":
    d=load()
    f=d.loc[d.TAD.between(4,18)].drop(columns="MTX")
    a,g,s=integrate(f,15)
    features=pd.DataFrame(dict(geom=g,mean=a,sd=s),index=f.index)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i,features) for i in range(28)]))
    print(worst(d,result).round(5).to_string(index=False))
    f,groups,avg,_=ensembles(d,result)
    b=avg["v49"]
    shift=avg["v60"]-b
    for i in [shift>1e-6,shift< -1e-6]:
        y=f.MTX.to_numpy()
        print("changed",sum(i),"mean",shift[i].mean(),"gain",np.sum((2*shift*(y-b)-shift**2)[i]))
