"""Late lognormal decision study. Run using v39 as cwd."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v39"))
from period import (data,np,pd,baseline,report,ProcessPoolExecutor,load_and_clean_data, predict, patch)
from scipy.special import ndtr
from catboost import CatBoostRegressor


def actions(mu,var):
    # Values are indexed by log variance-dependent offsets, not by query cohort.
    s2=var.clip(.04,4)[:,None]
    sd=np.sqrt(s2)
    step=-s2*np.linspace(0.,1.,51)
    w=np.log(2.)
    coverage=ndtr((step+w)/sd)-ndtr((step-w)/sd)
    ape=np.exp(step+.5*s2)*(2*ndtr((step+s2)/sd)-1)+1-2*ndtr(step/sd)
    for reward in (1.,3.,6.):
        index=(ape-reward*coverage).argmin(1)
        yield reward,np.exp(mu+step[np.arange(len(mu)),index])


def fold(job):
    d,i=job
    tr,b,x,v,p,q=data(d,i)
    y=tr.MTX.to_numpy()
    c,prior=baseline(tr,x,v,p,q)
    t=v.TAD.to_numpy()
    h=t>21
    e=x.TAD.to_numpy()>21
    u=q*c.predict(v)
    raw=u*np.exp(.1*np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)-.6*np.clip((t-84)/24,0,1))
    o={"v39":prior,"v28":raw}
    for name in ("direct","ratio"):
        model=CatBoostRegressor(loss_function="RMSEWithUncertainty",iterations=150,depth=5,learning_rate=.06,
             random_seed=42,thread_count=1,verbose=False,allow_writing_files=False)
        target=np.log(y[e]) if name=="direct" else np.log(y[e]/p[e])
        model.fit(x.loc[e],target)
        mu,log_sd=model.predict(v.loc[h],prediction_type="RawFormulaVal",thread_count=1).T
        if name=="ratio":
            mu+=np.log(q[h])
        for penalty,pred in actions(mu,np.exp(2*log_sd)):
            tmp=raw.copy()
            tmp[h]=np.sqrt(pred*raw[h])
            o[name,penalty]=tmp
    return b,o


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    for b,o in scores:
        t=d.TAD.to_numpy()[b]
        g=np.clip((t-21)/6,0,1)*np.clip((84-t)/12,0,1)
        for mix in (.5,1.,1.5):
            o["window",mix]=o["v28"]*(o["direct",1.]/o["v28"])**(mix*g)
    report(d,scores)
    for key in scores[0][1]:
        p=np.empty(len(d))
        for b,o in scores:
            p[b]=o[key]
        r=p/d.MTX.to_numpy()
        t=d.TAD.to_numpy()
        print(key,[(round(float(np.mean((r[m]>.5)&(r[m]<2))*100),2),round(float(np.mean(abs(r[m]-1))*100),2))
                   for m in [(t>21)&(t<=54),(t>54)&(t<=84),t>84]])
