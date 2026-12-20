"""Stability of exposure contrasts under training-patient deletion. Run in v54."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v54"))
from body import (read,rows,np,pd,load,gamma,gate,CORE,sets,stats,ProcessPoolExecutor,anchor,
                  ensembles,subsets,rank,density,mix,scale,HistGradientBoostingRegressor)


def pair(x,v,y):
    a=scale(x,"ffm","volume")
    model=HistGradientBoostingRegressor(loss="gamma",learning_rate=.06,max_iter=80,max_leaf_nodes=8,
                                        l2_regularization=8,random_state=42,early_stopping=False)
    model.fit(x[CORE],y/a,sample_weight=np.ones(len(a)))
    return scale(v,"ffm","volume")*model.predict(v[CORE]),gamma(x,v,y,"prior")


def fold(job):
    d,i=job
    b,x,v,y,base,patient=rows(d,i)
    w=gate(v.TAD.to_numpy())*density(x,v,patient)
    first,second=pair(x,v,y)
    out={"v49":base,"v54":mix(base,first,second,w)}
    rng=np.random.default_rng(42)
    keys=np.unique(patient)
    draws=[]
    for j in range(12):
        k=np.isin(patient,rng.choice(keys,3*len(keys)//4,replace=False))
        a,c=pair(x.loc[k],v,y[k])
        draws.append((a,c))
    draws=np.stack(draws)
    for level in (0,.5,1,1.5):
        for order in ("pooled","separate","contrast"):
            if order=="contrast":
                u=np.median(np.stack([np.broadcast_to(base,draws[:,0].shape),*draws.transpose(1,0,2)]),axis=0)
            else:
                u=draws.mean(1) if order=="pooled" else draws
            m=u.mean(0)-base
            z=np.sign(m)*np.maximum(abs(m)-level*u.std(0,ddof=1),0)
            if order=="separate":
                z=np.median(np.stack([np.zeros_like(base),*z]),axis=0)
            out[level,order]=base+w*z
    return b,out

if __name__=="__main__":
    d=load()
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i) for i in range(28)]))
    print(rank(d,result).round(6).to_string(index=False))
    f,groups,avg,_=ensembles(d,result)
    for a,b in [(6,9),(9,12),(12,15)]:
        k=f.TAD.between(a,b,inclusive="right").to_numpy()
        gains=[]
        for g in groups:
            gains.append(np.sum(((g["v49"]-f.MTX)**2-(g["v54"]-f.MTX)**2)[k]))
        print(a,b,sum(k),np.round(gains,2))
