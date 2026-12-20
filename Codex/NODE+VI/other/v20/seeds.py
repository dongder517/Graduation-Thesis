"""Repeat v19 development with fixed split, varied optimization seed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from main import SEED, load_and_clean_data, GroupKFold, report, run_fold
from concurrent.futures import ProcessPoolExecutor
import numpy as np

if __name__=="__main__":
    d,_=load_and_clean_data()
    it=list(GroupKFold(5,shuffle=True,random_state=SEED).split(d,groups=d.ID2))
    jobs=[(i+j*100,d,a,b,d.iloc[b].drop(columns="MTX"),True)
          for j in range(3) for i,(a,b) in enumerate(it)]
    p=np.empty((3,len(d)))
    y=d.MTX.to_numpy()
    with ProcessPoolExecutor(4) as pool:
        for k,(b,pred,ext) in enumerate(pool.map(run_fold,jobs)):
            assert ext is None
            p[k//5,b]=pred
            if k%5==4:
                report("seed "+str(k//5), y, p[k//5])
    report("mean",y,p.mean(0))
    print("variance decomposition",np.mean((p-y)**2),np.mean((p.mean(0)-y)**2),np.mean(p.var(0)))
    print("error correlation",np.corrcoef(p-y))
