"""Sensitivity to a common multiplicative concentration shift. Run from v56."""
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

def bound(x,v,y,base,prop):
    center=scale(v,"ffm","volume")*np.median(y/scale(x,"ffm","volume"))
    r=abs(np.log(base/center))
    return np.clip(prop,center*np.exp(-r),center*np.exp(r))


def fold(job):
    d,i=job
    b,x,v,y,base,patient=rows(d,i)
    w=gate(v.TAD.to_numpy())*density(x,v,patient)
    raw=sample(x,v,y,patient)
    out={"v49":base,"v56":base+w*(bound(x,v,y,base,raw)-base)}
    for offset in [-.1,-.05,0,.05,.1,.15]:
        candidate=bound(x,v,y,base,np.exp(offset)*raw)
        for amount in (.5,1.):
            out[offset,amount]=base+amount*w*(candidate-base)
    return b,out


def safety(d,results):
    f,groups,avg,(future,ahead)=ensembles(d,results)
    _,idx=np.unique(f.ID2,return_inverse=True)
    rnd=np.random.default_rng(42)
    samp=np.stack([rnd.choice(idx.max()+1,32,replace=False) for _ in range(5000)])
    y=f.MTX.to_numpy()
    b=avg["v49"]
    ratio=np.bincount(idx,weights=y)[samp].sum(1)/np.bincount(idx,weights=b)[samp].sum(1)
    tau=np.std(ratio,ddof=1)
    print("development ratios",np.quantile(ratio,[.1,.5,.9]),tau)
    table=rank(d,results)
    def shifted(frame,ps):
        y=frame.MTX.to_numpy()
        b=ps["v49"]
        loss=np.sum((y-b)**2)
        return {str(k):100*(1-(np.sum((y-m)**2)+2*tau*abs(y@(m-b)))/loss) for k,m in ps.items()}
    table["safe"]=table.key.map(shifted(f,avg))
    table["later"]=table.key.map(shifted(future,ahead))
    table["min_gain"]=table[["safe","later"]].min(axis=1)
    return table.sort_values(["ok","min_gain","score"],ascending=False)


if __name__=="__main__":
    d=load()
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i) for i in range(28)]))
    print(safety(d,result).round(6).to_string(index=False))
