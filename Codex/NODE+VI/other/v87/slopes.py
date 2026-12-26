"""Compare predicted origin with an unshifted PK prior, development OOF only."""
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
import numpy as np
import torch
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load,splits
import data_process as dp
import train, predict
def run(job):
    i,raw,held,idx=job
    train.set_seed(42+i)
    a,b=dp.split_and_normalize(raw,held)
    model=train.fit_base(a)
    return idx,predict.predict_test(model,b),predict.log_anchor(model,dp.create_inputs(b)).exp().numpy(),model.correction.numpy()
if __name__=="__main__":
    d=load()
    jobs=[(i,d.iloc[a],d.iloc[b].drop(columns="MTX"),b) for i,(a,b) in enumerate(splits(d)[:5])]
    p,z=np.empty((2,len(d)))
    with ProcessPoolExecutor(4) as pool:
        for ids,x,y,intercepts in pool.map(run,jobs):
            p[ids],z[ids]=x,y
            print("intercept",round(intercepts[0],3),"rates",np.round(1-intercepts[1:].reshape(2,-1),3))
    print("total",np.square(p-d.MTX).sum())
    for a,b in [(-1,1),(1,2),(2,4),(4,8),(8,16),(16,32)]:
        k=(d.TAD>a)&(d.TAD<=b)
        print(a,b,k.sum(),d.ID2[k].nunique(),"pred,unadjusted,observed",np.round([s[k].mean() for s in (p,z,d.MTX)],4),
              "sse",np.round([np.square(d.MTX[k]-s[k]).sum() for s in (p,z)],3))
