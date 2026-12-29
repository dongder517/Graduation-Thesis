"""X 相关先验下的局部高斯近似。只取训练给药、患者分组、时点，不使用实测浓度。"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v147/代码实现147"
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



N=1000
names=["CL","V1","V2","Q"]
recovery=[]
profiles=[]


def simulate(x,frame,year,design,extra):
    frame=frame.sort_values(["patient","group_id","TAD"],kind="stable").reset_index(drop=True)
    test=jacobian(x)
    j=jacobian(frame)
    hs=np.zeros((2,2,N,4,4))
    bs=np.zeros((2,2,N,4))
    size=np.zeros((2,N))
    for pi,ix in enumerate(frame.groupby("patient",sort=False).indices.values()):
        idx=frame.iloc[ix]
        course,groups=pd.factorize(idx.group_id)
        first=np.flatnonzero(~idx.group_id.duplicated())
        m=len(groups)
        assert np.array_equal(course[first],np.arange(m))
        A=np.zeros((4,4+m))
        A[:,:4]=np.diag(np.sqrt([sb,sv*(1-c*c),s2,sq]))
        A[1,0]=np.sqrt(sv)*c
        F=j[ix]@A
        F[np.arange(len(ix)),4+course]+=np.sqrt(sw)*j[ix,0]
        V=F@F.T+0.16*np.eye(len(ix))
        u=np.random.default_rng([147,year,pi,0]).normal(size=(4+m,N))
        err=np.random.default_rng([147,year,pi,extra]).normal(size=(len(ix),N))
        r=F@u+0.4*err
        active=r[first]>0
        keep=active[course]
        keep[first]=True
        size[0]+=len(ix)
        size[1]+=keep.sum(0)

        def add(mask,reps,scenario):
            z=j[ix[mask]]
            cov=V[np.ix_(mask,mask)]
            partial=r[np.ix_(mask,reps)]
            for meth,w in enumerate([np.linalg.solve(cov,z),z/np.diag(cov)[:,None]]):
                hs[scenario,meth,reps]+=w.T@z
                bs[scenario,meth,reps]+=partial.T@w

        add(np.ones(len(ix),dtype=bool),np.arange(N),0)
        unique,labels=np.unique(keep.T,axis=0,return_inverse=True)
        labels=labels.ravel()
        for l,mask in enumerate(unique):
            add(mask,np.flatnonzero(labels==l),1)

    # 全部时点的独立信息核对
    H=hs[0,0,0]
    np.testing.assert_allclose(H,information(frame),rtol=1e-10,atol=1e-9)
    B=np.linalg.inv(H)
    expected=v144.loc[(year,design),names].values.astype(float)
    np.testing.assert_allclose(np.sqrt(np.diag(B)),expected,rtol=1e-9)
    lam,U=np.linalg.eigh(H)
    weak=U[:,0]*np.sign(U[np.abs(U[:,0]).argmax(),0])
    for name,a in zip(names+["weak"],[*np.eye(4),weak]):
        t=np.sqrt(a@B@a)
        d=B@a/t
        np.testing.assert_allclose([a@d,d@H@d],[t,1.])
        if name=="weak":np.testing.assert_allclose(t,lam[0]**(-.5))
        profiles.append(dict(year=year,design=design,axis=name,shift=t,
                             **dict(zip(names,d)),effect=np.sqrt(np.mean((test@d)**2))))
    assert np.linalg.eigvalsh(hs).min()>0
    sol=np.linalg.solve(hs,bs[...,None]).squeeze(-1)
    np.testing.assert_allclose((hs@sol[...,None]).squeeze(-1),bs,atol=1e-9,rtol=1e-8)
    se=np.diagonal(np.linalg.inv(hs),axis1=-2,axis2=-1)**.5
    M=test.T@test/len(test)
    for a,label in enumerate(["fixed","trigger"]):
        for b,method in enumerate(["GLS","diagonal"]):
            reg=sol[a,b]
            rmse=np.sqrt(np.sum((reg@M)*reg)/N)
            for k,name in enumerate(names):
                v=reg[:,k]
                cover=(np.abs(v)<=1.959963984540054*se[a,b,:,k]).mean()
                recovery.append(dict(year=year,design=design,scenario=label,method=method,param=name,
                                     n=N,failed=0,mean_obs=size[a].mean(),bias=v.mean(),
                                     mcse=v.std(ddof=1)/np.sqrt(N),rmse=np.mean(v*v)**.5,coverage=cover,
                                     coverage_mcse=np.sqrt(cover*(1-cover)/N),log_mean_rmse=rmse))


v144=pd.read_csv(O.parent/"v144/等评价设计.csv").set_index(["year","design"])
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
    for seed,(scheme,frame) in enumerate([("observed",x),("move",y),("add",pd.concat([x,more],ignore_index=True))],1):
        simulate(x,frame,year,scheme,seed)
        print(year,scheme,"OK",flush=True)

rec=pd.DataFrame(recovery)
prof=pd.DataFrame(profiles)
assert len(rec)==144 and len(prof)==45
assert np.isfinite(rec.select_dtypes("number")).all().all() and np.isfinite(prof.select_dtypes("number")).all().all()
rec.to_csv(O/"模拟恢复.csv",index=False,mode="x")
prof.to_csv(O/"局部剖面.csv",index=False,mode="x")
