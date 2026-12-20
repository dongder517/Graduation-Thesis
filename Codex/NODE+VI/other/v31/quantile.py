"""From v30, dev only. Compare conditional quantiles for late measurements."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v29"),
              str(Path(__file__).resolve().parents[1]/"v30")]
from dispersion import deviation
from renal import (scale,read,load_and_clean_data,split_and_normalize,ResidualCalibrator,
                   np,ProcessPoolExecutor)
from mean import report
from catboost import CatBoostRegressor


def build(frame,x,p):
    z,r=scale(frame,x,p,"raw",False)
    g=scale(frame,x,p,"absolute",False)[1]
    return z.assign(pk_gfr=g,sd=deviation(frame,"raw"),sd_gfr=deviation(frame,"absolute")),r


def fold(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr,va=split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    t=v.TAD.to_numpy()
    z,u=build(tr,x,p)
    w,l=build(va,v,q)
    c=ResidualCalibrator().fit(z,np.log(tr.MTX.to_numpy()/u),tr.ID2,tr.group_id)
    base=l*c.predict(w)*np.exp(.1*np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)-.6*np.clip((t-84)/24,0,1))
    out={"v30":base}
    e=x.TAD.to_numpy()>21
    h=t>21
    for target in ("res","direct"):
        r=np.log(tr.MTX.to_numpy()[e])
        divisor=np.ones(h.sum())
        if target=="res":
            r-=np.log(p[e])
            divisor=q[h]
        for alpha in ((.25,.35,.45,.5) if "--full" in sys.argv else (.25,.35)):
            for power in ((0.,1.) if "--full" in sys.argv else (0.,)):
                model=CatBoostRegressor(loss_function=f"Quantile:alpha={alpha}",iterations=150,depth=5,
                    learning_rate=.06,random_seed=42,thread_count=1,allow_writing_files=False,verbose=False)
                weight=c.weights(tr.group_id,power)[e]
                model.fit(x.loc[e],r,sample_weight=weight/weight.mean())
                pred=base.copy()
                pred[h]=divisor*np.exp(model.predict(v.loc[h],thread_count=1))
                out[target,alpha,power]=pred
    return b,out


def metric(y,f):
    r=f/y
    return [round(z,4) for z in [100*((r>.5)&(r<2)).mean(),100*np.abs(r-1).mean(),((y-f)**2).sum()]]


if __name__=="__main__":
    d,_=load_and_clean_data()
    t,y=d.TAD.to_numpy(),d.MTX.to_numpy()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    candidates={}
    for key in scores[0][1]:
        p=np.empty(len(y))
        for b,out in scores:
            p[b]=out[key]
        if key=="v30":
            base=p
        candidates[key]=p
        if key!="v30" and "--full" not in sys.argv:
            continue
        for mix in ([1.] if key=="v30" else [1.,.5]):
            f=p**mix*base**(1-mix)
            print(key,mix,end=" ")
            report(y,t,f)
            print(*(metric(y[m],f[m]) for m in ((t>21)&(t<=54),(t>54)&(t<=84),t>84)))

    a=candidates["res",.35,0.]
    b=candidates["direct",.35,0.]
    c=candidates["direct",.25,0.]
    for rule in ["first","first_two","all","second"]:
        m=np.clip((54-t)/6,0,1)
        j=np.clip((t-84)/24,0,1)
        z=a**m*(base if rule=="first" else b)**(1-m)
        if rule in ("all","second"):
            z=(z if rule=="all" else b)**(1-j)*c**j
        w=np.clip((t-21)/6,0,1)
        if rule=="first_two":
            w*=1-j
        for power in (.5,1.):
            print(rule,power,end=" ")
            report(y,t,base*(z/base)**(w*power))
