"""Run from v25 after installing requirements. --cache writes only development predictions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from sklearn.model_selection import GroupKFold
from concurrent.futures import ProcessPoolExecutor
from data_process import SEED, load_and_clean_data, split_and_normalize
from train import fit_base, set_seed, crossfit_inputs
from model import ResidualCalibrator
from predict import residual_inputs, predict_test
from evaluate import calculate_clinical_metrics


def fold(args):
    i,raw,a,b=args
    train,valid=split_and_normalize(raw.iloc[a],raw.iloc[b].drop(columns="MTX"))
    set_seed(SEED+i)
    m=fit_base(train)
    x,p=crossfit_inputs(raw.iloc[a])
    _,insample=residual_inputs(m,train.drop(columns="MTX"))
    q,v=residual_inputs(m,valid)
    errors=np.log(train.MTX.to_numpy()/p)
    c=ResidualCalibrator().fit(x,errors,train.ID2,train.group_id)
    if "--cache" in sys.argv:
        np.savez(Path(__file__).parent/f"fold{i}.npz",a=a,b=b,p=p,q=v,cols=x.columns.to_numpy(str),
                 x=x.to_numpy(),valid=q.to_numpy(),insample=insample)
    return b, np.array([v,v*c.predict(q),predict_test(m,c,valid)]), (abs(errors).mean(),abs(np.log(train.MTX.to_numpy()/insample)).mean())


if __name__=="__main__":
    d,_=load_and_clean_data()
    jobs=[(i,d,a,b) for i,(a,b) in enumerate(GroupKFold(5,shuffle=True,random_state=SEED).split(d,groups=d.ID2))]
    out=np.zeros((3,len(d)))
    with ProcessPoolExecutor(4) as pool:
        for b,p,errors in pool.map(fold,jobs):
            out[:,b]=p
            print("mean abs log error held and in-sample",errors,flush=True)
    y=d.MTX.to_numpy()
    t=d.TAD.to_numpy()
    for key,p in zip(("base","hist","v25"),out):
        print(key,calculate_clinical_metrics(y,p))
        for lo,hi in [(-1,6),(6,15),(15,21),(21,84),(84,999)]:
            h=(t>lo)&(t<=hi)
            print(lo,hi,h.sum(),round(np.sum((y[h]-p[h])**2),3),round(np.mean(np.log(y[h]/p[h])),4))
