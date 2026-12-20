"""Run in v33 with v25 development cache. Resample whole development patients."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v31"))
from quantile import (np,ProcessPoolExecutor,build,read,load_and_clean_data,
                      split_and_normalize,ResidualCalibrator,report)
from predict import predict_test
from unittest.mock import patch
import predict


def ablate(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr,va=split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    z,u=build(tr,x,p)
    w,l=build(va,v,q)
    c=ResidualCalibrator().fit(z,np.log(tr.MTX.to_numpy()/u),tr.ID2,tr.group_id)
    with patch.object(predict,"residual_inputs",return_value=(w,l)):
        base=predict_test(None,c,w)
    out={"v33":base}
    t=w.TAD.to_numpy()
    h=t<=21
    alpha=np.clip((t[h]-4)/3,0,1)
    g=np.clip((t[h]-6)/2,0,1)*np.clip((18-t[h])/3,0,1)
    single=(w.fraction.to_numpy()[h]==1)
    first=w.loc[h].drop(columns=["sd","sd_gfr","pk_gfr"])
    second=first.assign(log_pk=np.log(w.pk_gfr.to_numpy()[h]))
    kernel=l[h]*c.kernel.predict(first)
    def eval_tree(models,frame):
        a,b,d=[np.exp(m.predict(frame)+.15) for m in models]
        return ((1-alpha)*a+alpha*(b+d)/2)*np.exp(frame.log_pk.to_numpy())
    raw=eval_tree(c.models[:3],first)
    alt=eval_tree(c.models[6:9],second)
    for key,r in [("CLCR",raw),("GFR",alt),("pair",.5*(raw+alt))]:
        for shift in (True,False):
            tree=r*np.exp(-.075*g*single*shift)
            for blend in (.5,.85):
                pred=base.copy()
                pred[h]=tree+blend*g*(kernel-tree)
                out[key,shift,blend]=pred
    return b,out


def assess(d,scores):
    t,y=d.TAD.to_numpy(),d.MTX.to_numpy()
    _,g=np.unique(d.ID2,return_inverse=True)
    n,s,q=[np.bincount(g,weights=w) for w in (np.ones(len(y)),y,y*y)]
    rng=np.random.default_rng(42)
    draws=np.array([rng.choice(len(n),76,replace=False) for _ in range(5000)])
    sst=q[draws].sum(1)-s[draws].sum(1)**2/n[draws].sum(1)
    for key in scores[0][1]:
        p=np.empty(len(y))
        for b,v in scores:
            p[b]=v[key]
        sse=np.bincount(g,weights=(y-p)**2)
        skill=1-sse[draws].sum(1)/sst
        print(key,end=" ")
        report(y,t,p)
        print("sampling",np.round(np.quantile(skill,[.1,.5,.9]),5),round(np.mean(skill>=.8),4),
              "worst fold",round(min(1-((y[b]-p[b])**2).sum()/((y[b]-y[b].mean())**2).sum() for b,_ in scores),6))


if __name__=="__main__":
    data,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(ablate,[(data,i) for i in range(5)]))
    assess(data,scores)
