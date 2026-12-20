"""Study changes relative to a separate exposure anchor. Run in v55."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v55"))
from stability import (read,rows,np,pd,load,gamma,gate,CORE,sets,stats,ProcessPoolExecutor,anchor,
                       ensembles,subsets,rank,density,mix,scale,HistGradientBoostingRegressor,pair)


def sample(x,v,y,patient):
    keys=np.unique(patient)
    rng=np.random.default_rng(42)
    draws=[]
    for j in range(12):
        keep=np.isin(patient,rng.choice(keys,3*len(keys)//4,replace=False))
        draws.append(pair(x.loc[keep],v,y[keep]))
    return np.mean(draws,axis=(0,1))


def fold(job):
    d,i=job
    b,x,v,y,base,patient=rows(d,i)
    w=gate(v.TAD.to_numpy())*density(x,v,patient)
    proposal=sample(x,v,y,patient)
    out={"v49":base,"v55":base+w*(proposal-base)}
    for name,ref in [("prior",np.exp(v.log_pk.to_numpy())),("alt",v.alt.to_numpy()),
                ("dose",anchor(v,"dose")),("ffm",scale(v,"ffm","volume"))]:
        if name in ("dose","ffm"):
            st=anchor(x,"dose") if name=="dose" else scale(x,"ffm","volume")
            ref=ref*np.median(y/st)
        a=np.log(base/ref)
        c=np.log(proposal/ref)
        for rule,z in [("restore",np.clip(c,np.minimum(0,a),np.maximum(0,a))),
                       ("distance",np.clip(c,-abs(a),abs(a))),
                       ("agree",np.where(a*c>0,c,a)),
                       ("depart",np.where((c-a)*a>0,c,a))]:
            out[name,rule]=base+w*(ref*np.exp(z)-base)
    return b,out


if __name__=="__main__":
    d=load()
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i) for i in range(28)]))
    print(rank(d,result).round(6).to_string(index=False))
    f,groups,avg,(future,ahead)=ensembles(d,result)
    for frame,u in [(f,avg),(future,ahead)]:
        orig=u["v49"]
        delta=u["v55"]-orig
        for k in [delta < -1e-6,delta > 1e-6]:
            y=frame.MTX.to_numpy()
            gain=2*(y-orig)*delta-delta**2
            print(sum(k),delta[k].mean(),gain[k].sum(),np.sum(delta[k]**2))
