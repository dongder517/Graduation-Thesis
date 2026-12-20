"""Development ablation run from v51. No external targets."""
from risk import (read, rows, np, pd, load, gamma, gate, CORE, sets, stats, ProcessPoolExecutor,
                  anchor, ensembles, subsets)
from sklearn.linear_model import GammaRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor


def models(x,v,y):
    s,a=anchor(x,"dose"),anchor(v,"dose")
    yield "prior",gamma(x,v,y,"prior")
    scaler=StandardScaler().fit(x[CORE])
    linear=GammaRegressor(alpha=.5,max_iter=500).fit(scaler.transform(x[CORE]),y/s)
    yield "linear",a*linear.predict(scaler.transform(v[CORE]))
    forest=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=10,max_features=.7,n_jobs=1,
                               random_state=42).fit(x[CORE],y/s)
    yield "forest",a*forest.predict(v[CORE])


def fold(job):
    d,i=job
    b,x,v,y,base,_=rows(d,i)
    first=gamma(x,v,y)
    g=gate(v.TAD.to_numpy())
    out={"v49":base,"v51":base+.5*g*(first-base)}
    for name,other in models(x,v,y):
        consensus=np.median(np.stack([base,first,other]),axis=0)
        for cap in (1.10,1.25,np.inf):
            target=np.clip(consensus,base/cap,base*cap)
            for power in (.25,.5,1.):
                out[name,cap,power]=base+power*g*(target-base)
    return b,out


def rank(d,results):
    f,groups,avg,(future,ahead)=ensembles(d,results)
    r=dict(subsets(f,avg))
    def score(frame,method):
        return stats(frame.MTX.to_numpy(),method)
    rows=[]
    original=score(f,avg["v49"])
    future_ref=score(future,ahead["v49"])
    for key,v in avg.items():
        a=score(f,v)
        t=score(future,ahead[key])
        o=score(f,groups[0][key])
        obj=.8*r[key][1]+.2*r[key][2]
        good=a[2]>=original[2] and a[3]<=original[3] and a[4]<original[4] and t[4]<future_ref[4]
        rows.append((str(key),good,obj,*r[key][:3],*a[[0,2,3]],*t[[0,2,3]],*o[[0,2,3]]))
    return pd.DataFrame(rows,columns="key ok score wins mean worst r2 hit ape future fh fa single sh sa".split()).sort_values(
        ["ok","score"],ascending=False)


if __name__=="__main__":
    d=load()
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i) for i in range(28)]))
    print(rank(d,result).round(6).to_string(index=False))
