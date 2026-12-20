"""Recheck development predictions, patient clustering and 76-patient sampling variability."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from main import SEED, load_and_clean_data, GroupKFold, report, run_fold
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def samples(d,y,p):
    _,g=np.unique(d.ID2,return_inverse=True)
    stats=np.stack([np.bincount(g,weights=x) for x in
                    [np.ones(len(d)),y,y*y,(y-p)**2,(d.TAD<=6).astype(float)]],axis=1)
    rng=np.random.default_rng(SEED)
    b=np.array([rng.choice(len(stats),76,replace=False) for _ in range(5000)])
    n,s,q,r,early=stats[b].sum(axis=1).T
    skill=1-r/(q-s**2/n)
    for h in [np.ones(len(n),bool),early<=3,early>=8]:
        print("76-patient draws",h.sum(),"percentiles",np.quantile(skill[h],[.025,.5,.975]),"fraction >=.8",np.mean(skill[h]>=.8))


if __name__=="__main__":
    d,_=load_and_clean_data()
    it=GroupKFold(5,shuffle=True,random_state=SEED).split(d,groups=d.ID2)
    jobs=[(i,d,a,b,d.iloc[b].drop(columns="MTX"),True) for i,(a,b) in enumerate(it)]
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(run_fold,jobs))
    p=np.empty(len(d))
    for b,pred,ext in results:
        assert ext is None
        p[b]=pred
    y=d.MTX.to_numpy()
    report("development",y,p)
    d["res"]=np.log(y/p)
    for lo,hi in [(3,18),(21,84),(84,999)]:
        a=d[(d.TAD>lo)&(d.TAD<=hi)].groupby(["ID2","group_id"]).res.mean()
        b=a.groupby(level=0).shift(1)
        print(lo,hi,"courses",len(a),"pairs",b.count(),"correlation",a.corr(b))
    samples(d,y,p)
