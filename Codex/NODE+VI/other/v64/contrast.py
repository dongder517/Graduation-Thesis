"""Compare alternative ways of pooling two positive exposure estimates. Run from v63."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v63"))
from timing import (np,pd,load,stats,ProcessPoolExecutor,ensembles,integrate,
                    CORE,HistGradientBoostingRegressor,transform,third,proposed,cells)


def correction(base,w,v,proposal):
    delta=proposal-base
    factor=.25+.25*np.clip((v.TAD.to_numpy()-9)/3+.5,0,1)
    return base+w*np.where(delta<0,factor*delta,delta)


def fold(job):
    b,x,v,y,base,patient,p,q,w,prop,z=proposed(job)
    out={"v49":base,"v63":correction(base,w,v,(prop+z)/2)}
    for label in ("third", "ensemble", "balanced"):
        for power in [-2,-1,0,1,2,3]:
            a=.25 if label=="third" else .75 if label=="ensemble" else .5
            if power==0:
                other=prop**a*z**(1-a)
            else:
                other=(a*prop**power+(1-a)*z**power)**(1./power)
            out[label,power]=correction(base,w,v,other)
    out["single third"]=correction(base,w,v,z)
    out["single ensemble"]=correction(base,w,v,prop)
    return b,out


if __name__=="__main__":
    d=load()
    f=d.loc[d.TAD.between(4,18)].drop(columns="MTX")
    a,g,s=integrate(f,15)
    features=pd.DataFrame(dict(geom=g,mean=a,sd=s),index=f.index)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i,features) for i in range(28)]))
    print("First three segment lines refer to v49 changes against itself.")
    print(cells(d,result).round(5).to_string(index=False))
    f,groups,avg,_=ensembles(d,result)
    for a,b in [(6,9),(9,12),(12,15)]:
        k=f.TAD.between(a,b,inclusive="right").to_numpy()
        print("components",a,b)
        y=f.MTX.to_numpy()
        for name in ["v49","v63","single third","single ensemble"]:
            print(name,np.round(stats(y[k],avg[name][k]),5))
