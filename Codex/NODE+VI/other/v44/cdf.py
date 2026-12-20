"""Fold-only conditional CDF ablation from v43 with development cache."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v42"))
from marginal import (data, np, pd, predict, patch, load_and_clean_data, ResidualCalibrator,
                      report, ProcessPoolExecutor,correction,split_and_normalize)
from catboost import CatBoostRegressor
from scipy.special import ndtr
from data_process import _cfg


def design(job):
    d,i=job
    tr,b,x,v,p,q=data(d,i)
    f,g=split_and_normalize(tr,d.iloc[b].drop(columns="MTX"))
    e=x.TAD.to_numpy()<=21
    t=v.TAD.to_numpy()
    h=t<=21
    def augmented(frame,z,w,use):
        alt=w.copy()
        alt[use]*=correction(frame)["all","geo"][use]**.25
        return z.assign(alt=alt,**{k:frame[k].to_numpy() for k in _cfg["history"][0]})
    u,l=augmented(f,x,p,e),augmented(g,v,q,h)
    y=tr.MTX.to_numpy()
    r=np.log(y/p)
    c=ResidualCalibrator().fit(u,r,tr.ID2,tr.group_id,y)
    with patch.object(predict,"residual_inputs",return_value=(l,q)):
        base=predict.predict_test(None,c,v)
        c.weight=0
        raw=predict.predict_test(None,c,v)
    return tr,b,x,v,p,q,e,h,t,c,base,raw,u,l


def fold(job):
    tr,b,x,v,p,q,e,h,t,c,base,raw,u,l=design(job)
    out={"v43":base,"old":raw}
    gate=np.clip((t-21)/6,0,1)*np.clip((84-t)/12,0,1)
    use=gate>0
    z=np.log(tr.MTX.to_numpy()[~e,None])
    bins=np.linspace(-6,4,41)
    a=np.exp(bins)
    ratio=a[None,:]/a[:,None]
    for smooth in (0.,.25):
        label=(z<=bins[:-1]+.125).astype(float) if not smooth else ndtr((bins[:-1]+.125-z)/smooth)
        m=CatBoostRegressor(loss_function="MultiRMSE",iterations=100,depth=4,learning_rate=.08,
              random_seed=42,thread_count=1,allow_writing_files=False,verbose=False)
        m.fit(x.loc[~e],label)
        cdf=np.sort(m.predict(v.loc[use],thread_count=1).clip(0,1),axis=1)
        pmf=np.diff(cdf,axis=1,prepend=0.,append=1.)
        for reward in (1,3,6):
            cost=abs(ratio-1)-reward*((ratio>.5)&(ratio<2))
            risk=pmf@cost
            choice=a[risk.argmin(1)]
            for k in (.25,.5):
                pred=raw.copy()
                pred[use]*=(choice/raw[use])**(k*gate[use])
                out[smooth,reward,k]=pred
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
