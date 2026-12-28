"""只取三个向前训练折的给药与时间字段，模拟信息与参数恢复。"""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

O=Path(__file__).resolve().parent
D=O.parents[1]/"code/v133/代码实现133/data/full"
folds=pd.read_csv(O.parent/"v133/分折.csv",index_col="fold")
theta=np.log([4.52,18.4,2.18,.063])
keys=[f"{k}_{j}" for k in ["AMT","duration","lag"] for j in range(3)]
sigma=.4
rows=[]
for yr in (2019,2021,2023):
    key=f"t{yr}"
    file=D/f"{key}.fit.csv"
    assert sha256(file.read_bytes()).hexdigest()==folds.loc[key,"full_fit"]
    frame=pd.read_csv(file,usecols=["group_id","TAD",*keys],float_precision="round_trip")
    extra=frame.drop_duplicates("group_id").merge(pd.DataFrame({"new":[0.,3.,6.,8.]}),how="cross")
    extra["TAD"]=extra.pop("new")
    rich=pd.concat([frame,extra]).drop_duplicates(["group_id","TAD"])
    for label,df in [("recorded_mid",frame[(frame.TAD>6)&(frame.TAD<=15)]),
                     ("recorded",frame),("add_0_3_6_8",rich)]:
        amt,duration,lag=df[keys].values.reshape(-1,3,3).transpose(1,0,2)
        t=df.TAD.to_numpy()
        def logc(z,speed=1.):
            cl,v1,v2,q=np.exp(z)
            k,h,g=cl/v1,q/v1,q/v2
            s=k+h+g
            a=(s+np.sqrt(s*s-4*k*g))/2
            b=k*g/a
            w=(a-g)/(a-b)
            def term(rate):
                r=rate*np.maximum(duration,1e-8)
                return (amt*(-np.expm1(-r)/r)*np.exp(-lag*rate)).sum(1)*np.exp(-rate*speed*t)
            return np.log((w*term(a)+(1-w)*term(b))/v1)
        def jac(step):
            return np.stack([(logc(theta+e)-logc(theta-e))/(2*step) for e in step*np.eye(4)],axis=1)
        j=jac(1.e-4)
        np.testing.assert_allclose(j,jac(5.e-5),atol=2.e-8,rtol=1.e-6)
        v=np.linalg.svd(j,compute_uv=False)
        c=j[:,0]@j[:,1]/np.linalg.norm(j[:,0])/np.linalg.norm(j[:,1])
        h=1.e-4
        speed=(logc(theta,np.exp(h))-logc(theta,np.exp(-h)))/(2*h)
        proj=j@np.linalg.lstsq(j,speed,rcond=None)[0]
        remain=np.linalg.norm(speed-proj)/np.linalg.norm(speed)
        tt=theta+np.array([.1,-.1,.1,-.1])
        target=logc(tt)
        calls=[]
        def recover(y):
            res=least_squares(lambda z:logc(z)-y,theta,bounds=(theta-2.,theta+2.),max_nfev=800)
            calls.append((res.nfev,res.success,int(np.max(abs(res.x-theta))>1.999)))
            assert res.success,(yr,label,res.nfev)
            return res.x
        clean=recover(target)
        assert np.max(abs(clean-tt))<1e-4
        rng=np.random.default_rng(133)
        trials=np.stack([recover(target+sigma*rng.standard_normal(len(t)))-tt for _ in range(32)])
        rows.append(dict(fold=key,design=label,n=len(t),courses=df.group_id.nunique(),
                         max_calls=max(k[0] for k in calls),at_bound=sum(k[2] for k in calls),cos_CL_Vc=c,cond=v[0]/v[-1],info_min=(v[-1]/sigma)**2,
                         speed_unique_norm=remain,exact_max=float(np.max(abs(clean-tt))),
                         **dict(zip(["CL","Vc","Vp","Q"],np.sqrt((trials**2).mean(0))))))
result=pd.DataFrame(rows)
print(result.round(5).to_string(index=False))
result.to_csv(O/"设计模拟.csv",index=False,mode="x")
