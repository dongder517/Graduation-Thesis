"""Compare disagreement relative to the prior spread. Run from v65."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v65"))
from clearance import (np,pd,load,stats,ProcessPoolExecutor,ensembles,integrate,correction,
                       CORE,HistGradientBoostingRegressor,transform,third,proposed,cells,blend)


def proposal(v,prop,z):
    share=.5+.5*np.clip((v.dose_time.to_numpy()-15)/3+.5,0,1)
    return blend(prop,z,share)


def fold(job):
    b,x,v,y,base,patient,p,q,w,prop,z=proposed(job)
    raw=proposal(v,prop,z)
    out={"v49":base,"v65":correction(base,w,v,raw)}
    sd=q.sd.to_numpy()
    for name,a in [("branches",abs(np.log(z/prop))),("shift",abs(np.log(raw/base))),
                   ("prior",abs(np.log(base)-v.log_pk.to_numpy()))]:
        for width in (.1,.25,.5,1.):
            d=a/(sd*width)
            for kernel,m in [("normal",np.exp(-.5*d*d)),("rational",1/(1+d*d))]:
                out[name,width,kernel]=correction(base,w*m,v,raw)
    return b,out


if __name__=="__main__":
    d=load()
    f=d.loc[d.TAD.between(4,18)].drop(columns="MTX")
    a,g,s=integrate(f,15)
    features=pd.DataFrame(dict(geom=g,mean=a,sd=s),index=f.index)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i,features) for i in range(28)]))
    print('Initial segment lines compare v49 to itself.')
    print(cells(d,result).round(5).to_string(index=False))
    f,groups,avg,_=ensembles(d,result)
    delta=avg["v65"]-avg["v49"]
    e=f.MTX.to_numpy()-avg["v49"]
    for a,b in [(6,9),(9,12),(12,15)]:
        k=f.TAD.between(a,b,inclusive="right").to_numpy()
        print("change",a,b,np.mean(delta[k]),np.sum((2*e*delta)[k]),np.sum(delta[k]**2))
