"""固定 X 的前向输出差异剖面，仅使用训练设计。"""
import os,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares
from scipy.linalg import null_space
o=Path(__file__).resolve().parent
v=o.parents[1]/'code/v149/代码实现149'
sys.path.insert(0,str(v))
os.environ.update(MTX_ARM='X',MTX_PROFILE='full')
from data_process import create_inputs,QUERY
from model import NeuroPK_Phase2
plan=pd.read_csv(o/'分折.csv',index_col='fold')
ref=pd.read_csv(o/'reference.csv',index_col='tag')
def check(f,key):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==key
def setup(yr):
    name=f't{yr}'
    f=v/'data/full'/(name+'.fit.csv')
    check(f,plan.loc[name,'full_fit'])
    x=pd.read_csv(f,usecols=QUERY,float_precision='round_trip')
    tag='full_X_'+name
    file=v/'model'/(tag+'.pt')
    check(file,ref.loc[tag,'weights'])
    w=torch.load(file,weights_only=True,map_location='cpu')
    assert w['task']==tag
    inp=create_inputs(x[QUERY],w['scaler'])
    m=NeuroPK_Phase2()
    m.load_state_dict(w['state'])
    m.eval().requires_grad_(False)
    out=[]
    hook=m.net.velocity.register_forward_hook(lambda mod,inputs,y:out.append(y.double().numpy()))
    loc,rate=m.net(*inp[:3])
    hook.remove()
    phi=loc.double().numpy()
    act=out[0]
    knots=m.ode_solver.knots.numpy()
    h=np.diff(knots)
    idx=inp[3].numpy()
    time=inp[4].double().numpy()
    dt=np.clip(time[:,None]-knots[:-1],0,h)
    right=dt**2/(2*h)
    basis=np.zeros((len(time),len(knots)))
    basis[:,:-1]+=dt-right
    basis[:,1:]+=right
    basis[:,-1]+=np.maximum(time-knots[-1],0)
    amt,dur,lag=inp[2].double().numpy().transpose(2,0,1)
    dur=dur.clip(1e-8)
    def pred(d,u):
        tau=basis[:,0]+(basis[:,1:]*np.exp(np.tanh(act+u))[idx]).sum(1)
        cl,v1,v2,q=np.exp(phi+d).T
        k,g=cl/v1,q/v2
        s=k+q/v1+g
        a=(s+np.sqrt(s*s-4*k*g))/2
        b=k*g/a
        mix=(a-g)/(a-b)
        slow=g*(q/v1)/((a-g)*(a-b))
        def term(rate):
            prod=rate[:,None]*dur
            end=(amt*np.exp(-lag*rate[:,None])*(-np.expm1(-prod)/prod)).sum(1)
            return end[idx]*np.exp(-rate[idx]*tau)
        return np.log((mix[idx]*term(a)+slow[idx]*term(b))/v1[idx])
    y=pred(0,0)
    truth=m(inp,0.)[:,0].log().numpy()
    np.testing.assert_allclose(y,truth,atol=2e-6,rtol=2e-6)
    return pred,y,time
rows=[]
for yr in [2019,2021,2023]:
    pred,y,t=setup(yr)
    def jac(h):
        return np.column_stack([(pred(a,0)-pred(-a,0))/(2*h) for a in h*np.eye(4)])
    j=jac(.0001)
    np.testing.assert_allclose(j,jac(.00005),rtol=1e-6,atol=1e-8)
    _,sv,vt=np.linalg.svd(j,full_matrices=False)
    weak=vt[-1]*np.sign(vt[-1,np.abs(vt[-1]).argmax()])
    for lab,a in zip(['CL','V1','V2','Q','weak'],[*np.eye(4),weak]):
        B=null_space(a[None,:])
        for sign in (-1,1):
            base=sign*np.log(1.2)*a
            initial=np.mean((pred(base,0)-y)**2)**.5
            for free in (False,True):
                bounds=np.r_[np.full(3,np.log(2.)),np.ones(9 if free else 0)]
                def loss(z):
                    return pred(base+B@z[:3],z[3:] if free else 0)-y
                for start in (0,1,-1):
                    z=start*.2*np.cos(np.arange(len(bounds)))*bounds
                    fit=least_squares(loss,z,bounds=(-bounds,bounds),method='trf',max_nfev=80)
                    d=base+B@fit.x[:3]
                    assert abs(d@a-sign*np.log(1.2))<1.e-10
                    err=fit.fun**2
                    rows.append(dict(year=yr,parameter=lab,sign=sign,free=free,start=start,
                       ok=fit.success,status=fit.status,boundary=np.sum(abs(fit.x)>=bounds-1.e-5),
                       nfev=fit.nfev,condition=sv[0]/sv[-1],initial=initial,
                       rmse=err.mean()**.5,first=err[t<=6].mean()**.5,
                       second=err[(t>6)&(t<=15)].mean()**.5,late=err[t>15].mean()**.5,
                       **dict(zip(['CL','V1','V2','Q'],d))))
        print(yr,lab,flush=True)
z=pd.DataFrame(rows)
assert len(z)==180
z.to_csv(o/'非线性剖面.csv',index=False,mode='x')
