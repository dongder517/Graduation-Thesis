"""Replay v72 propagation on observed times, grouped within a course."""
import sys
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load, splits
from main import run_fold

if __name__=="__main__":
    d=load()
    jobs=[(i,d.iloc[a],b,d.iloc[b].drop(columns="MTX"),None) for i,(a,b) in enumerate(splits(d)[:5])]
    out=np.empty(len(d))
    with ProcessPoolExecutor(3) as pool:
        for ids,p,_ in pool.map(run_fold,jobs):
            out[ids]=p
    f=d.assign(pred=out).sort_values("TAD")
    ratios=f.pred/f.groupby("group_id").pred.shift()
    print("pairs",ratios.count(),"positive",sum(ratios>1),"over_tol",sum(ratios>1.000001),"max",ratios.max(),"SSE",sum((out-d.MTX)**2))
