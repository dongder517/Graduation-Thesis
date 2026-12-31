"""冻结后无标签诊断。按折 fork，持有文件仅为本折查询及新权重。"""
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import expm
import torch

sys.path.insert(0,str(Path.cwd()))
from main import HERE,DATA,O,JOBS,PREFIX,lockdown,sha,warm,set_seed
from data_process import create_inputs,QUERY,ARM,PROFILE
from model import NeuroPK_Phase2,prior_samples,prior_point


def matrix_check(loc,seg,index,tau,c,eps):
    # 在固定五个行位置和三个先验节点做独立增广矩阵指数，输入不依赖观察标签。
    err=[]
    for i in np.linspace(0,len(index)-1,5,dtype=int):
        row=int(index[i])
        for j in [0,40,80]:
            cl,v1,v2,q=loc[row,j].double().exp().numpy()
            K=np.array([[-(cl+q)/v1,q/v2],[q/v1,-q/v2]])
            amount=np.zeros(2)
            for dose,h,lag in seg[row].double().numpy():
                if dose==0:
                    continue
                M=np.zeros((3,3))
                M[:2,:2]=K
                M[0,2]=dose/h
                amount+=expm(K*lag)@expm(M*h)[:2,2]
            reference=(expm(K*float(tau[i]))@amount)[0]/v1
            value=float(c[i,j])
            np.testing.assert_allclose(value,reference,rtol=1e-8,atol=1e-10)
            err.append(abs(value-reference))
    return max(err)


@torch.no_grad()
def diagnose(m,inputs):
    x,clinical,seg,ix,t=inputs
    loc,r=m.net(x,clinical,seg)
    solver=m.ode_solver
    eps,w=prior_samples(3)
    params=loc[:,None]+m.omega*eps
    def solve(h=t,ss=seg,rates=r,theta=params):
        return solver(theta,ss,ix,m.clock_time(ss,ix,h),rates)
    def agg(c):
        assert torch.isfinite(c).all() and (c>0).all()
        return prior_point(c,w,True)
    c=solve()
    torch.testing.assert_close(c,m(inputs,eps),rtol=1e-10,atol=1e-12)
    base=agg(c)
    def other(order):
        z,v=prior_samples(order)
        cc=m(inputs,z)
        assert cc.isfinite().all() and cc.min()>0
        return prior_point(cc,v,True)
    p8,p625=other(None),other(5)
    out={'n':len(t)}
    from predict import predictive_interval
    # Label-free fixed row positions for interval quadrature diagnostics only.
    if ARM in ("X","N"):
        endpoints=[]
        for order in (3,5):
            z,v=prior_samples(order)
            v=v.double()/v.double().sum()
            jj=torch.linspace(0,len(t)-1,min(len(t),32)).round().long()
            out['interval_n']=len(jj)
            cv=m((x,clinical,seg,ix[jj],t[jj]),z)
            endpoints.append(predictive_interval(cv.log(),v,m.log_noise.exp().double()))
        for name,aa,bb in zip(["lo","hi"],*endpoints):
            d=(aa/bb-1).abs().numpy()
            assert np.isfinite(d).all()
            out[name+"_diff_max"]=float(d.max())
            out[name+"_diff_p95"]=float(np.quantile(d,.95))
    for label,a,b in [('q8_81',p8,base),('q81_625',base,p625)]:
        delta=(a/b-1).abs().numpy()
        for tag,func in [('mean',np.mean),('median',np.median),('p95',lambda x:np.quantile(x,.95)),('max',np.max)]:
            out[label+'_'+tag]=float(func(delta))
    vel=m.net.velocity
    for j,h in enumerate([1,2,4,8,16,32,64,128,256]):
        out['b'+str(h)]=float(vel.bias[j])
        out['wnorm'+str(h)]=float(vel.weight[j].norm())
    shared=r.clone()
    shared[:,1:6]=vel.bias[:5].tanh().exp()
    change=(agg(solve(rates=shared))-base).abs()
    out.update(mask_mae=float(change.mean()),mask_max=float(change.max()),
               mask_sse=float(change.square().sum()),early_range=float((r[:,:6].amax(0)-r[:,:6].amin(0)).max()),
               min_late_sd=float(r[:,6:].std(0).min()),CL_sd=float(loc[:,0].exp().std()))
    out.update(gate_norm=float(torch.linalg.vector_norm(m.net.gate.weight)),
               peripheral_norm=float(torch.linalg.vector_norm(m.net.head.weight[2:])))
    assert out['early_range']>0 and min(out['min_late_sd'],out['CL_sd'])>0
    # 固定网络、速度、先验及其余参数，只将一个神经残差换成偏置。
    # 这不是重训、推理校准或模型选择。始终只汇总无标签绝对偏移。
    for j,label in [(2,'V2'),(3,'Q')]:
        out[label+'_norm']=float(m.net.head.weight[j].norm())
        mu=loc.clone()
        mu[:,j]=m.net.typical(clinical)[:,j]+m.net.head.bias[j]
        alt=agg(solve(theta=mu[:,None]+m.omega*eps))
        shift=(alt-base).abs()
        for group,mask in [('early',t<=6),('mid',(t>6)&(t<=15)),('late',t>15)]:
            if mask.sum()>=5:
                out['n_'+group]=int(mask.sum())
                out['ablate_'+label+'_'+group]=float(shift[mask].mean())
    tau=solver.clock(r,ix,m.clock_time(seg,ix,t))
    out['matrix_max_abs']=matrix_check(params,seg,ix,tau,c,eps)
    rateslope=(agg(solve(h=t+1e-4)).log()-base.log())/1e-4
    assert (rateslope<0).all()
    out['negative']=int((rateslope<0).sum())
    if PREFIX!="full_base":
        return out
    # 每个疗程单独估计四个自由参数时，查询个数给出灵敏度秩的上界。
    counts=torch.bincount(ix)
    assert (counts>0).all()
    out.update(curves=int(len(counts)),few=int((counts<4).sum()),one=int((counts==1).sum()))
    cols=[]
    # 原参数是对数，沿每个坐标微扰，固定输入、速度和先验节点。
    masks={'all':t>=0,'early':t<=6,'mid':(t>6)&(t<=15),'late':t>15}
    def means(name,x):
        for g,mask in masks.items():
            if mask.sum()>=5:
                out[name+'_'+g]=float(x[mask].mean())
                out['n_'+g]=int(mask.sum())
    for j,label in enumerate(['CL','V1','V2','Q']):
        d=torch.zeros_like(params,dtype=torch.double)
        d[...,j]=1e-4
        plus=agg(solve(theta=params.double()+d))
        minus=agg(solve(theta=params.double()-d))
        elasticity=(plus.log()-minus.log())/(2e-4)
        cols.append(elasticity.numpy())
        means(label+'_elasticity',elasticity)
        means(label+'_abs_elasticity',elasticity.abs())
    jac=np.stack(cols,axis=1)
    sv=np.linalg.svd(jac,compute_uv=False)
    out.update(jac_ratio=float(sv[-1]/sv[0]),jac_collinear=float(sv[0]/sv[-1]))
    for j in range(4):
        for k in range(j,4):
            out[f"gram_{j}{k}"]=float(jac[:,j]@jac[:,k])
    # 正速度和正双指数系数使停滴后的时间导数严格为负。
    rate=(agg(solve(h=t+1e-4)).log()-base.log())/1e-4
    assert (rate<0).all()
    means('dlogp_dt',rate)
    out['negative']=int((rate<0).sum())
    before=agg(solve(h=(t-.5).clamp_min(0)))
    after=agg(solve(h=t+.5))
    assert (before>=base*(1-1e-12)).all() and (after<=base*(1+1e-12)).all()
    dt=torch.maximum(before-base,base-after)
    # 段界及总量不动，时钟门保持原输入。将段内质量集中于两端给出极限包络。
    cl,v1,v2,q=params.double().exp().unbind(-1)
    k,u,v=cl/v1,q/v1,q/v2
    s=k+u+v
    alpha=.5*(s+(s*s-4*k*v).sqrt())
    beta=k*v/alpha
    w1=(alpha-v)/(alpha-beta)
    dose,h,lag=seg.double()[:,None].unbind(-1)
    def boundary(g):
        def mode(z):
            return (dose*(-z[...,None]*g).exp()).sum(-1)[ix]*(-z[ix]*tau[:,None]).exp()
        return agg((w1[ix]*mode(alpha)+(1-w1[ix])*mode(beta))/v1[ix])
    lower,upper=boundary(lag+h),boundary(lag)
    assert (lower<=base*(1+1e-10)).all() and (upper>=base*(1-1e-10)).all()
    for label,d in [('time',dt),('shape',torch.maximum(base-lower,upper-base))]:
        means(label+'_abs',d)
        means(label+'_relative',d/base)
        out[label+'_L2sq']=float(d.square().sum())
    means('mask_abs',change)
    return out


def job(fold,seed):
    key=PREFIX+'_'+fold
    paths=[DATA/PROFILE/(fold+'.query.csv'),HERE/'model'/(key+'.pt')]
    os.closerange(3,1+max(map(int,os.listdir('/proc/self/fd'))))
    fs=[p.open('rb') for p in paths]
    lockdown()
    src=[h.read() for h in fs]
    for h in fs:
        h.close()
    set_seed(seed)
    q=pd.read_csv(io.BytesIO(src[0]),float_precision='round_trip')
    assert list(q)==QUERY
    weights=torch.load(io.BytesIO(src[1]),map_location='cpu',weights_only=True)
    assert weights['task']==key
    m=NeuroPK_Phase2().eval()
    m.load_state_dict(weights['state'],strict=True)
    result=diagnose(m,create_inputs(q,weights['scaler']))
    result.update(task=key,profile=PROFILE,arm=ARM,fold=fold,pid=os.getpid(),query=sha(src[0]),weights=sha(src[1]))
    os.write(1,(json.dumps(result,allow_nan=False)+'\n').encode())


if __name__=='__main__':
    assert __debug__
    set_seed(42)
    warm()
    np.polynomial.hermite_e.hermegauss(5)
    pd.read_csv(io.StringIO('a\n1\n'),float_precision='round_trip')
    expm(np.eye(3))
    np.linalg.svd(np.eye(4),compute_uv=False)
    np.quantile([1,2],.95)
    live=set()
    for fold,seed in JOBS:
        pid=os.fork()
        if pid==0:
            try:
                job(fold,seed)
            except BaseException as e:
                tb=e.__traceback__
                lines=[]
                while tb:
                    lines.append(tb.tb_lineno)
                    tb=tb.tb_next
                print(type(e).__name__,lines,file=sys.stderr,flush=True)
                os._exit(1)
            os._exit(0)
        live.add(pid)
        if len(live)==2:
            done,status=os.wait()
            live.remove(done)
            assert status==0
    for pid in live:
        assert os.waitpid(pid,0)[1]==0
