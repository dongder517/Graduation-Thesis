"""Compare clocks for the share of each exposure estimate. Run in v64."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v64"))
from contrast import (np,pd,load,stats,ProcessPoolExecutor,ensembles,integrate,correction,
                      CORE,HistGradientBoostingRegressor,transform,third,proposed,cells)


def blend(prop,z,share):
    return (share*prop**3+(1-share)*z**3)**(1./3)


def fold(job):
    b,x,v,y,base,patient,p,q,w,prop,z=proposed(job)
    out={"v49":base,"v64":correction(base,w,v,blend(prop,z,.75))}
    t=v.TAD.to_numpy()
    k=((v.CLCR/98)**.49*(v.ALB/40)**.35*.89**(v.Age>60)).to_numpy()
    for clock,u in [("elapsed",t),("renal",t*k),("since_start",v.dose_time.to_numpy()-3),
                    ("average",(t+v.duration_TOTAL.to_numpy()/2-1.5)*k)]:
        for center in [9,12]:
            r=np.clip((u-center)/3+.5,0,1)
            for a,c in [(.25,.75),(.75,.25),(.5,1.),(1.,.5)]:
                share=a+(c-a)*r
                out[clock,center,a,c]=correction(base,w,v,blend(prop,z,share))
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
    for k in ["v49","v64"]:
        y=f.MTX.to_numpy()
        print(k,"SSE",np.round([np.sum((g[k]-y)**2) for g in groups],3),"mean forecast SSE",np.sum((avg[k]-y)**2))
