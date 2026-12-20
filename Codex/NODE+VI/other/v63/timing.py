"""Robustness by elapsed time and cohort differences. Run in v62."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v62"))
from covariates import (np,pd,load,stats,ProcessPoolExecutor,ensembles,integrate,worst,pieces,
                        CORE,HistGradientBoostingRegressor,transform,third,adjusted)


def proposed(job):
    b,x,v,y,base,patient,p,q,w,prop,z=pieces(*job)
    z=third(transform(x)["dose"],transform(v)["dose"],y,p,q)
    return b,x,v,y,base,patient,p,q,w,prop,z


def cells(d,result):
    tab=worst(d,result)
    f,_,avg,_=ensembles(d,result)
    for a,b in [(6,9),(9,12),(12,15)]:
        k=f.TAD.between(a,b,inclusive="right").to_numpy()
        _,idx=np.unique(f.ID2.to_numpy()[k],return_inverse=True)
        n=idx.max()+1
        rnd=np.random.default_rng(42)
        samp=np.stack([rnd.choice(n,round(n*32/300),replace=False) for _ in range(5000)])
        y=f.MTX.to_numpy()[k]
        base=avg["v49"][k]
        def total(z):
            return np.bincount(idx,weights=z)[samp].sum(1)
        groups=np.argsort(total(y)/total(base)).reshape(5,-1)
        r=total((y-base)**2)
        score={str(name):(100*(1-total((y-p[k])**2)/r))[groups].mean(1) for name,p in avg.items()}
        print(a,b,n,samp.shape[1],np.round(score.get("v62",score["v49"]),5))
        tab["bin"+str(a)]=tab.key.map({k:min(v) for k,v in score.items()})
    tab["lower"]=tab[["bin6","bin9","bin12"]].min(axis=1)
    return tab.sort_values(["ok","lower","least"],ascending=False)


def fold(job):
    b,x,v,y,base,patient,p,q,w,prop,z=proposed(job)
    t=v.TAD.to_numpy()
    delta=(prop+z)/2-base
    out={"v49":base,"v62":adjusted(base,w,prop,z)}
    for center in [9,10.5,12]:
        r=np.clip((t-center)/3+.5,0,1)
        for left,right in [(0,.5),(.25,.5),(.5,.25),(.5,0),(0,1),(1,0),(.25,.75),(.75,.25)]:
            factor=left+r*(right-left)
            out[center,left,right]=base+w*np.where(delta<0,factor*delta,delta)
    return b,out


if __name__=="__main__":
    d=load()
    f=d.loc[d.TAD.between(4,18)].drop(columns="MTX")
    a,g,s=integrate(f,15)
    features=pd.DataFrame(dict(geom=g,mean=a,sd=s),index=f.index)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i,features) for i in range(28)]))
    print(cells(d,result).round(5).to_string(index=False))
