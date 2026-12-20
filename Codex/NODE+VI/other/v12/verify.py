"""Recompute predecessor OOF predictions only, run in any version directory."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from main import run_fold, report, _cfg, SEED, GroupKFold, load_and_clean_data
from concurrent.futures import ProcessPoolExecutor
import numpy as np

if __name__=="__main__":
    d,t=load_and_clean_data()
    it=GroupKFold(5,shuffle=True,random_state=SEED).split(d,groups=d.ID2)
    jobs=[(i,d,a,b,t,True) for i,(a,b) in enumerate(it)]
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(run_fold,jobs))
    p=np.empty(len(d))
    for b,pred,o in results:
        assert o is None
        p[b]=pred
    y=d.MTX.to_numpy()
    report("dev",y,p)
    for lo,hi in [(-1,6),(6,15),(15,21),(21,84),(84,999)]:
        h=(d.TAD>lo)&(d.TAD<=hi)
        print(lo,hi,h.sum(),round(np.sum((p[h]-y[h])**2),3),round(np.mean(np.log(y[h]/p[h])),6))
        report("time",y[h],p[h])
