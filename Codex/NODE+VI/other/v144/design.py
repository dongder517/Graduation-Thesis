"""X 相关先验下的局部高斯近似。只取训练给药、患者分组、时点，不使用实测浓度。"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v144/代码实现144"
cfg=json.loads((V/"config.json").read_text())
par=np.log(cfg["model"]["pk_init"])
sb,sw=cfg["cl_variances"]
sv,s2,sq=cfg["model"]["distribution_variances"]
a,b,r=cfg["reference_covariance"]
c=r/np.sqrt(a*b)
plan=pd.read_csv(O/"分折.csv",index_col="fold")
keys=[f"{k}_{i}" for k in ["AMT","duration","lag"] for i in range(3)]


def jacobian(data):
    amt,duration,lag=data[keys].values.reshape(-1,3,3).transpose(1,0,2)
    time=data.TAD.to_numpy()
    def logc(z):
        cl,v1,v2,q=np.exp(z)
        k,h,g=cl/v1,q/v1,q/v2
        s=k+h+g
        a=(s+np.sqrt(s*s-4*k*g))/2
        b=k*g/a
        w=(a-g)/(a-b)
        def term(rate):
            r=rate*np.maximum(duration,1e-8)
            return (amt*(-np.expm1(-r)/r)*np.exp(-lag*rate)).sum(1)*np.exp(-rate*time)
        return np.log((w*term(a)+(1-w)*term(b))/v1)
    def jac(h):
        return np.column_stack([(logc(par+u)-logc(par-u))/(2*h) for u in np.eye(4)*h])
    j=jac(1e-4)
    np.testing.assert_allclose(j,jac(5e-5),atol=2e-8,rtol=1e-6)
    return j


def information(frame):
    """在线性高斯模型中消去随机效应，计算四维群体均值信息。"""
    j=jacobian(frame)
    ans=np.zeros((4,4))
    for ix in frame.groupby("patient").indices.values():
        course,names=pd.factorize(frame.group_id.iloc[ix])
        A=np.zeros((4,4+len(names)))
        A[:,:4]=np.diag(np.sqrt([sb,sv*(1-c*c),s2,sq]))
        A[1,0]=np.sqrt(sv)*c
        F=j[ix]@A
        F[np.arange(len(ix)),4+course]+=np.sqrt(sw)*j[ix,0]
        cov=F@F.T+0.4**2*np.eye(len(ix))
        ans+=j[ix].T@np.linalg.solve(cov,j[ix])
    return ans


results=[]
for year in [2019,2021,2023]:
    f=f"t{year}"
    src=V/"data/full"/(f+".fit.csv")
    assert hashlib.sha256(src.read_bytes()).hexdigest()==plan.loc[f,"full_fit"]
    x=pd.read_csv(src,usecols=["patient","group_id","TAD",*keys],float_precision="round_trip")
    x=x.sort_values(["patient","group_id","TAD"],kind="stable").reset_index(drop=True)
    y=x.copy()
    g=x.groupby("group_id")
    for k,when in ((1,3.),(0,8.)):
        y.loc[(g.cumcount(ascending=False)==k)&(g.patient.transform("size")>=2),"TAD"]=when
    more=x.drop_duplicates("group_id").merge(pd.DataFrame({"t":[3.,8.]}),how="cross")
    more["TAD"]=more.pop("t")
    # 评价时点固定为原设计；与任何训练设计均不共享随机效应。
    test=jacobian(x)
    for what,frame in [("observed",x),("move",y),("add",pd.concat([x,more],ignore_index=True))]:
        H=information(frame)
        B=np.linalg.inv(H)
        assert np.linalg.eigvalsh(B).min()>0
        var=np.sum((test@B)*test,axis=1)
        def rms(mask):
            return float(np.sqrt(var[mask].mean()))
        results.append(dict(year=year,design=what,n=len(frame),n_eval=len(x),condition=np.linalg.cond(H),
                            rmse_all=rms(x.TAD>=0),rmse_first=rms(x.TAD<=6),rmse_second=rms((x.TAD>6)&(x.TAD<=15)),
                            **dict(zip(["CL","V1","V2","Q"],np.sqrt(np.diag(B))))))
z=pd.DataFrame(results)
print(z.round(5).to_string(index=False))
z.to_csv(O/"等评价设计.csv",index=False,mode="x")
