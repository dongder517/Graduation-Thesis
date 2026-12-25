"""Evaluate residual gradients within new patient groups using OOF predictions only."""
import sys
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load, splits, stats
from main import run_fold

if __name__=="__main__":
    d=load()
    jobs=[(i,d.iloc[a],b,d.iloc[b].drop(columns="MTX"),None) for i,(a,b) in enumerate(splits(d)[:5])]
    out=np.empty(len(d))
    with ProcessPoolExecutor(4) as pool:
        for ids,p,_ in pool.map(run_fold,jobs):
            out[ids]=p
    f=d.assign(pred=out).sort_values("TAD")
    ratios=f.pred/f.groupby("group_id").pred.shift()
    print("pairs",ratios.count(),"over_tol",sum(ratios>1.000001),"max",ratios.max(),"SSE",sum((out-d.MTX)**2))
    for a,b in [(-1,6),(6,15),(21,84),(84,np.inf)]:
        for lower,upper in [(0,98),(98,np.inf)]:
            g=f[(f.TAD>a)&(f.TAD<=b)&(f.CLCR>lower)&(f.CLCR<=upper)]
            y=g.MTX.to_numpy()
            p=g.pred.to_numpy()
            print(a,b,lower,len(g),g.ID2.nunique(),"ratio",np.median(p/y),"log_sd",np.log(p/y).std(),"bias",(p-y).mean(),"hit_mape",stats(y,p)[2:4])
