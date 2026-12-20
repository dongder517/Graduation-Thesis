"""Development-only changes of exposure units, from v53."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v52"))
from risk import (read, rows, np, pd, load, gamma, gate, CORE, sets, stats, ProcessPoolExecutor,
                  anchor, ensembles, subsets)
from consensus import rank
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v53"))
from support import distances, PK
from sklearn.ensemble import HistGradientBoostingRegressor


def density(x,v,patient):
    r=distances(x,v,patient,PK,"plain")[:,1]
    lo,hi=np.quantile(r[:len(x)],[.25,.90])
    return np.clip((hi-r[len(x):])/(hi-lo),0,1)


def mix(base,first,second,w):
    return base+w*(np.median(np.stack([base,first,second]),axis=0)-base)


def scale(z,body,method):
    if body=="ffm":
        den=np.where(z.Gender==1,6680+216*z.BMI,8780+244*z.BMI)
        m=(9270*z.BW/den/50).to_numpy()
    elif body=="weight":
        m=z.BW.to_numpy()/70
    else:
        m=z.BSA2.to_numpy()/1.73
    if method=="renal":
        cl=((z.CLCR/98)**.49*(z.ALB/40)**.35*.89**(z.Age>60)).to_numpy()
    elif method=="size":
        cl=m**(.61 if body=="area" else .75)
    else:
        cl=m
    return z.AMT_TOTAL.to_numpy()/(1000*m)*np.exp(-(4.91/18.4)*(z.TAD.to_numpy()*cl/m-10))


def fold(job):
    d,i=job
    b,x,v,y,base,patient=rows(d,i)
    w=gate(v.TAD.to_numpy())*density(x,v,patient)
    prior=gamma(x,v,y,"prior")
    out={"v49":base,"v53":mix(base,gamma(x,v,y),prior,w)}
    for body in ("ffm","area","weight"):
        for method in ("renal","size","volume"):
            reg=HistGradientBoostingRegressor(loss="gamma",max_iter=80,max_leaf_nodes=8,
                   learning_rate=.06,l2_regularization=8,random_state=42,early_stopping=False)
            reg.fit(x[CORE],y/scale(x,body,method),sample_weight=np.ones(len(y)))
            other=scale(v,body,method)*reg.predict(v[CORE])
            out[body,method]=mix(base,other,prior,w)
    return b,out


if __name__=="__main__":
    d=load()
    f=d.drop_duplicates("group_id")
    ratio=f.CLCR*.818*f.Cr/((140-f.Age)*f.BW)
    print(f.groupby("Gender").size(),ratio.groupby(f.Gender).median())
    print("max BMI discrepancy",abs(f.BMI-f.BW*1e4/f.H**2).max())
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i) for i in range(28)]))
    print(rank(d,result).round(6).to_string(index=False))
