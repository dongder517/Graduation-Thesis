"""Run from v31 with v25 dev cache. Test candidate infusion-based pooling."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v31"))
from quantile import build,read,load_and_clean_data,split_and_normalize,ResidualCalibrator,np,ProcessPoolExecutor,report
from sklearn.ensemble import HistGradientBoostingRegressor


def add(frame,x):
    amount=frame.filter(regex="^AMT_[0-9]+$").to_numpy()
    duration=frame.filter(regex="^duration_[0-9]+$").to_numpy()
    lag=frame.filter(regex="^lag_[0-9]+$").to_numpy()
    frac=amount/amount.sum(axis=1,keepdims=True)
    moment=((duration/2+lag)*frac).sum(axis=1)
    second=((duration**2/12+(duration/2+lag)**2)*frac).sum(axis=1)
    rate=amount/np.maximum(duration,1e-8)
    return x.assign(age_dose=moment,spread=np.sqrt(np.maximum(second-moment**2,0)),first=duration[:,0],
                    rate_first=rate[:,0],rate_max=rate.max(1),elapsed=moment+frame.TAD.to_numpy())


def fold(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr,va=split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    t=v.TAD.to_numpy()
    z,u=build(tr,x,p)
    w,l=build(va,v,q)
    r=np.log(tr.MTX.to_numpy()/u)
    c=ResidualCalibrator().fit(z,r,tr.ID2,tr.group_id)
    base=l*c.predict(w)*np.exp(.1*np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)-.6*np.clip((t-84)/24,0,1))
    out={"v31":c.adjust_late(w,base)}
    k=z.drop(columns=["pk_gfr","sd","sd_gfr"])
    j=w.drop(columns=["pk_gfr","sd","sd_gfr"])
    e=x.TAD.to_numpy()<=21
    h=t<=21
    for plus in (False,True):
        left,right=(add(tr,k),add(va,j)) if plus else (k,j)
        for group in ("pool","separate","partial"):
            pred=base.copy()
            for flag in (True,False):
                same=(x.fraction.to_numpy()==1)==flag
                test=h&((v.fraction.to_numpy()==1)==flag)
                fit=e&same if group=="separate" else e
                weight=c.weights(tr.ID2,.5)[fit]
                if group=="partial":
                    weight*=np.where(same[fit],1,.2)
                model=HistGradientBoostingRegressor(loss="absolute_error",max_iter=80,max_leaf_nodes=10,
                      learning_rate=.06,l2_regularization=8,early_stopping=False,random_state=42)
                model.fit(left.loc[fit],r[fit].clip(-3,3),sample_weight=weight/weight.mean())
                pred[test]=l[test]*np.exp(model.predict(right.loc[test])+.15)
            out[plus,group]=pred
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    t,y=d.TAD.to_numpy(),d.MTX.to_numpy()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    for key in scores[0][1]:
        p=np.empty(len(y))
        for b,v in scores:
            p[b]=v[key]
        if key=="v31":
            base=p
            report(y,t,p)
            for m in [t<=6,(t>6)&(t<=15),(t>15)&(t<=21)]:
                for g in (True,False):
                    f=m&((d.fraction.to_numpy()==1)==g)
                    print(g,f.sum(),d.ID2[f].nunique(),np.mean(np.log(y[f]/p[f])),((y[f]-p[f])**2).sum())
            continue
        for mode,g in [("all",1),("mid",np.clip((t-4)/3,0,1)*np.clip((20-t)/4,0,1))]:
            print(key,mode,end=" ")
            report(y,t,base+.5*g*(p-base))
