"""X 相关先验下的局部高斯近似。只取训练给药、患者分组、时点，不使用实测浓度。"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v143/代码实现143"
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


def kl(P,extra):
    n=len(P)
    # 其余列只有对角元，患者和疗程共享第一列
    L=np.diag(1/np.sqrt(np.diag(P)))
    ids=[0]+([1] if extra else [])+list(range(4,n))
    block=P[np.ix_(ids,ids)]
    a=np.linalg.solve(block,np.eye(len(ids))[:,0])
    L[ids,0]=a/np.sqrt(a[0])
    np.testing.assert_allclose((P@L)[ids[1:],0],0.,atol=1e-9)
    S=L@L.T
    d=.5*(np.trace(P@S)-n-np.linalg.slogdet(P)[1]-2*np.log(np.diag(L)).sum())
    return d,S


out=[]
for year in [2019,2021,2023]:
    f=f"t{year}"
    src=V/"data/full"/(f+".fit.csv")
    assert hashlib.sha256(src.read_bytes()).hexdigest()==plan.loc[f,"full_fit"]
    frame=pd.read_csv(src,usecols=["patient","group_id","TAD",*keys],float_precision="round_trip")
    j=jacobian(frame)
    for sigma in [0.4,0.8]:
        stats=[]
        for ix in frame.groupby("patient").indices.values():
            course,names=pd.factorize(frame.group_id.iloc[ix])
            nc=len(names)
            A=np.zeros((4,4+nc))
            A[:,:4]=np.diag(np.sqrt([sb,sv*(1-c*c),s2,sq]))
            A[1,0]=np.sqrt(sv)*c
            F=j[ix]@A
            F[np.arange(len(ix)),4+course]+=np.sqrt(sw)*j[ix,0]
            P=np.eye(4+nc)+F.T@F/sigma**2
            exact=np.linalg.inv(P)
            x,S=kl(P,False)
            y,T=kl(P,True)
            assert x+1e-9>=y and y>=-1e-9
            # 在原设计上检查后验潜在对数浓度方差的平均绝对误差
            def err(B):
                return np.abs(np.sum((F@(B-exact))*F,axis=1)).mean()
            stats.append((x,y,err(S),err(T)))
        s=np.array(stats)
        out.append(dict(year=year,sigma=sigma,patients=len(s),kl_X=s[:,0].mean(),kl_beta=s[:,1].mean(),
                        kl_gain=(s[:,0]-s[:,1]).mean(),var_error_X=s[:,2].mean(),var_error_beta=s[:,3].mean(),
                        worsened=int((s[:,2]<s[:,3]).sum()),improved=int((s[:,2]>s[:,3]).sum())))
z=pd.DataFrame(out)
print(z.round(6).to_string(index=False))
z.to_csv(O/"局部后验诊断.csv",index=False,mode="x")
