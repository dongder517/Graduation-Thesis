"""Run from v23. Requires catboost 1.2.8 and its Python dependencies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from main import SEED, load_and_clean_data, GroupKFold, report, split_and_normalize
from train import set_seed, fit_model
from predict import residual_inputs,predict_test
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor


def trial(job):
    i,d,a,b=job
    set_seed(SEED+i)
    tr,va,_=split_and_normalize(d.iloc[a],d.iloc[b],d.iloc[b])
    m,c=fit_model(tr)
    x,p=residual_inputs(m,tr.drop(columns="MTX"))
    q,v=residual_inputs(m,va.drop(columns="MTX"))
    base=predict_test(m,c,va.drop(columns="MTX"))
    out={"v23":base}
    t=q.TAD.to_numpy()
    h=x.TAD.to_numpy()<=21
    w=c.weights(tr.ID2,.5)[h]
    for loss in ("MAE","RMSE","Huber:delta=0.5"):
        for target in ("pk","convolution"):
            model=CatBoostRegressor(boosting_type="Ordered",iterations=120,learning_rate=.06,
                                    l2_leaf_reg=6,depth=5,loss_function=loss,random_seed=SEED,
                                    thread_count=1,allow_writing_files=False,verbose=False)
            def level(f,prior):
                if target=="pk":
                    return prior
                mass=np.zeros(len(f))
                for j in range(3):
                    duration=f["duration_"+str(j)].to_numpy().clip(min=1e-8)
                    lag=f["lag_"+str(j)].to_numpy()
                    mass+=f["AMT_"+str(j)].to_numpy()*-np.expm1(-.25*duration)/(.25*duration)*np.exp(-.25*lag)
                return np.sqrt(prior*mass/25*np.exp(-.25*f.TAD.to_numpy()))
            y=np.log(tr.MTX.to_numpy()/level(tr,p)).clip(-1.6,1.6)
            model.fit(x.loc[h],y[h],sample_weight=w/w.mean())
            alt=level(va,v)*np.exp(model.predict(q,thread_count=1)+.13)
            gate=np.clip((t-4)/3,0,1)*np.clip((20-t)/4,0,1)
            out[(loss,target)]=base+gate*(alt-base)
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    jobs=[(i,d,a,b) for i,(a,b) in enumerate(GroupKFold(5,shuffle=True,random_state=SEED).split(d,groups=d.ID2))]
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(trial,jobs))
    y=d.MTX.to_numpy()
    t=d.TAD.to_numpy()
    out={}
    for k in results[0][1]:
        p=np.empty(len(d))
        for b,v in results:
            p[b]=v[k]
        out[k]=p
        for mix in [1.,.5]:
            f=p*mix+out["v23"]*(1-mix)
            mask=(t>6)&(t<=15)
            print(k,mix,*(round(float(z),6) for z in (r2_score(y,f),r2_score(y[mask],f[mask]),100*np.mean((f/y>.5)&(f/y<2)),100*np.mean(abs(f/y-1)))))
