"""Smooth time-only decision losses. Run from v47."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v44"))
from cdf import design,load_and_clean_data,ProcessPoolExecutor,report,np,pd


def fold(job):
    tr,b,x,v,p,q,e,h,t,c,base,raw,u,l=design(job)
    out={"v47":base,"raw":raw}
    actions=np.exp(np.linspace(-7,3,201))
    y=tr.MTX.to_numpy()[~e]
    a=actions[None,:]/y[:,None]
    trtime=x.TAD.to_numpy()[~e]
    use=t>21
    for width in (.10,.25):
        diff=(np.log(t[use,None])-np.log(trtime))/width
        weights=np.exp(-.5*diff**2)
        ape=weights@abs(a-1)
        cov=weights@((a>.5)&(a<2)).astype(float)
        for benefit in (1,4):
            act=actions[(ape-benefit*cov).argmin(1)]
            for start in (21,54,84):
                pred=raw.copy() if start<84 else base.copy()
                gate=np.clip((t[use]-start)/6,0,1)
                pred[use]*=(act/pred[use])**(.5*gate)
                out[width,benefit,start]=pred
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    print("last window",d.MTX[d.TAD>84].describe())
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
