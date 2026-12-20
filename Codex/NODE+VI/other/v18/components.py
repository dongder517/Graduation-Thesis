"""Run inside v17. Only the development set is scored."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from main import SEED, load_and_clean_data, split_and_normalize, GroupKFold, report, _cfg
from train import set_seed, fit_model
from predict import predict_test, residual_inputs
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import r2_score


def fold(job):
    i,d,a,b,mode=job
    tr,va,_=split_and_normalize(d.iloc[a],d.iloc[b],d.iloc[b])
    set_seed(SEED+i)
    v=np.array([.042754+.059220,.037696,.088392,.152580])
    if mode=="mao":
        _cfg["model"]["omega"]=np.sqrt(v).tolist()
    elif mode=="half":
        _cfg["model"]["omega"]=np.sqrt((v+np.square([.18,.15,.40,.45]))/2).tolist()
    else:
        _cfg["model"]["omega"]=[.18,.15,.40,.45]
    _cfg["cl_variances"]=[.11,.09] if mode=="arshad" else [.042754,.059220]
    m,c,late=fit_model(tr)
    va=va.drop(columns="MTX")
    x,p=residual_inputs(m,va)
    return mode,b,predict_test(m,c,late,va),p*c.predict(x)


if __name__=="__main__":
    d,_=load_and_clean_data()
    it=list(GroupKFold(5,shuffle=True,random_state=SEED).split(d,groups=d.ID2))
    modes=["v17","mao","half","arshad"]
    jobs=[(i,d,a,b,mode) for mode in modes for i,(a,b) in enumerate(it)]
    preds={k:np.empty((2,len(d))) for k in modes}
    t,y=d.TAD.to_numpy(),d.MTX.to_numpy()
    h=(t>6)&(t<=15)
    with ProcessPoolExecutor(4) as pool:
        for j,(key,b,p,r) in enumerate(pool.map(fold,jobs)):
            preds[key][0,b]=p
            preds[key][1,b]=r
            if j%5==4:
                report(key,y,preds[key][0])
                print("R2 6-15", r2_score(y[h],preds[key][0,h]),flush=True)
    for key,(p,r) in preds.items():
        for shift in [0.,.05,.10]:
            corr=shift*np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)-.6*np.clip((t-84)/24,0,1)
            report(key+" late "+str(shift),y,r*np.exp(corr))
