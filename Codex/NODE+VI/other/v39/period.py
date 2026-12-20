"""Use v38 as cwd; the cache contains only inter-patient development predictions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v38"))
from cohort import (data, np, pd, predict, patch, load_and_clean_data, ResidualCalibrator,
                    report, ProcessPoolExecutor, HistGradientBoostingRegressor)


def baseline(tr,x,v,p,q,klass=ResidualCalibrator):
    y=tr.MTX.to_numpy()
    c=klass().fit(x,np.log(y/p),tr.ID2,tr.group_id,y,p)
    with patch.object(predict,"residual_inputs",return_value=(v,q)):
        return c,predict.predict_test(None,c,v)


def features(frame,x,mode):
    year=frame.start.dt.year.to_numpy()
    if mode=="year":
        return x.assign(year=year)
    if mode=="block":
        return x.assign(year=(year-2015)//2)
    if mode=="clock":
        start=2*np.pi*x.hour.to_numpy()/24
        stop=start+2*np.pi*x.duration_TOTAL.to_numpy()/24
        return x.assign(cos_start=np.cos(start),sin_start=np.sin(start),cos_stop=np.cos(stop),sin_stop=np.sin(stop))
    return x.assign(year=year, single_year=year*(x.fraction.to_numpy()==1),
                    change=(year-2020)*x.TAD.to_numpy())


def trial(job):
    d,i=job
    tr,b,x,v,p,q=data(d,i)
    y=tr.MTX.to_numpy()
    c,base=baseline(tr,x,v,p,q)
    o={"v38":base}
    r=np.log(y/p)
    e=x.TAD.to_numpy()<=21
    t=v.TAD.to_numpy()
    h=t<=21
    g=np.clip((t-4)/3,0,1)*np.clip((20-t)/4,0,1)
    ratio=c.ratio
    initial=ratio.predict(v.loc[h])
    w=c.weights(tr.ID2,.5)[e]
    weights=(c.cohort_weights(y,tr.ID2)[e]*p[e]**2)**.5
    for mode in ("year","block","clock","interact"):
        z=features(tr,x,mode)
        u=features(d.iloc[b],v,mode)
        for kind in ("tree","ratio"):
            if kind=="tree":
                m=c.models[1]
                m.fit(z.loc[e],r[e].clip(-3,3),sample_weight=w/w.mean())
                alt=q[h]*np.exp(m.predict(u.loc[h])+.15)
            else:
                m=c.ratio
                m.fit(z.loc[e],(y[e]/p[e]).clip(np.exp(-1.6),np.exp(1.6)),sample_weight=weights/weights.mean())
                alt=q[h]*np.maximum(m.predict(u.loc[h]),.05)
            f=base.copy()
            f[h]=alt
            o[mode,kind]=base+.5*g*(f-base)
            if kind=="ratio":
                adj=base.copy()
                adj[h]+=.5*g[h]*(alt-q[h]*np.maximum(.05,initial))
                o[mode,"replace"]=adj
    return b,o


def byyear(d,scores):
    y=d.MTX.to_numpy()
    p=np.empty(len(y))
    for b,o in scores:
        p[b]=o["v38"]
    for yr in (2016,2019,2021,2022):
        end={2016:2019,2019:2021,2021:2022,2022:2025}[yr]
        m=d.start.dt.year.between(yr,end-1).to_numpy()&(d.TAD.to_numpy()>6)&(d.TAD.to_numpy()<=15)
        f=d.loc[m]
        print(yr,len(f),f.ID2.nunique(),np.round([f.TAD.median(),f.duration_TOTAL.median(),f.AMT_TOTAL.median(),
            (f.fraction==1).mean(),np.median(y[m]),np.mean(np.log(y[m]/p[m])),np.sum((y[m]-p[m])**2)],4))


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(4) as pool:
        scores=list(pool.map(trial,[(d,i) for i in range(5)]))
    byyear(d,scores)
    report(d,scores)
