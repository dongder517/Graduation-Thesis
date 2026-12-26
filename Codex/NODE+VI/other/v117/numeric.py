"""预设时钟与二室状态测试，仅合成数据。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import torch
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from model import DifferentiableTwoCompSolver
from data_process import ARM

assert __debug__ and ARM=="new"
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
solver=DifferentiableTwoCompSolver()
grid=solver.knots.numpy()
times=np.unique(np.r_[grid,.001,3.7,6.11,13.1,82.8,120.,315.,600.])
t=torch.tensor(times)
ix=torch.zeros(len(t),dtype=torch.long)
seg=np.array([[1700.,.5,3.4],[5000.,2.,1.8],[600.,.4,0.]])
rng=np.random.default_rng(20261226)
maxerr=np.zeros(3)
for case in range(10):
    pk=np.exp(rng.uniform(np.log([1.2,8.,.8,.01]),np.log([14.,38.,8.,.8])))
    cl,v1,v2,q=pk
    rates=np.r_[1.,np.exp(rng.uniform(-1,1,len(grid)-1))]
    r=torch.tensor(rates)[None]
    p=torch.tensor(pk).log()[None,None]
    K=np.array([[-(cl+q)/v1,q/v2],[q/v1,-q/v2]])
    initial=np.zeros(2)
    for dose,h,lag in seg:
        M=np.zeros((3,3))
        M[:2,:2]=K
        M[0,2]=dose/h
        initial+=expm(K*lag) @ expm(M*h)[:2,2]
    with torch.no_grad():
        solver.eta.zero_()
    tau=solver.clock(r,ix,t)
    grad=torch.autograd.grad(tau.sum(),solver.eta)[0]
    torch.testing.assert_close(grad,-.5*solver.beta0*tau.square().sum())
    tau=tau.detach()
    ref=np.array([(expm(K*s)@initial)[0]/v1 for s in tau.numpy()])
    def predict(tt,scale=1.):
        return solver(p,torch.tensor(seg*[[scale,1,1]])[None],ix[:len(tt)],tt,r)[:,0]
    np.testing.assert_allclose(predict(t).detach(),ref,rtol=1e-8,atol=1e-9)
    with torch.no_grad():
        solver.eta.fill_(case/5)
    T=solver.clock(r,ix,t)
    assert T[0]==0 and (T.diff()>0).all() and (T<=tau+1e-10).all()
    y=predict(t)
    torch.testing.assert_close(predict(t,1.25),1.25*y)
    kappa=solver.eta.item()*solver.beta0
    def rhs(s,x):
        speed=np.interp(s,grid,rates)
        m=speed/(1+kappa*x[2])
        return [*(m*K@x[:2]),speed,m*x[0]*cl/v1]
    state=[np.r_[initial,0.,0.]]
    for left,right in zip(times,times[1:]):
        sol=solve_ivp(rhs,(left,right),state[-1],method="DOP853",rtol=1e-12,atol=1e-13)
        assert sol.success
        state.append(sol.y[:,-1])
    state=np.array(state)
    exact=np.array([expm(K*s)@initial for s in T.detach().numpy()])
    mass=abs(exact.sum(1)+state[:,3]-initial.sum())/initial.sum()
    assert exact.min()>=-1e-10 and mass.max()<1e-9
    np.testing.assert_allclose(exact,state[:,:2],rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(y.detach(),state[:,0]/v1,rtol=1e-7,atol=1e-8)
    jump=max(float((predict((solver.knots+sgn*1e-8).clamp_min(0))-predict(solver.knots)).detach().abs().max()) for sgn in (-1,1))
    assert jump/(initial.sum()/v1)<1e-6
    if case>0:
        torch.autograd.gradcheck(lambda a,b:solver.slow_clock(a,b*solver.beta0),
                                 (tau.requires_grad_(),solver.eta),eps=1e-6,atol=2e-5,rtol=2e-4)
    fresh=DifferentiableTwoCompSolver()
    fresh.load_state_dict(solver.state_dict(),strict=True)
    torch.testing.assert_close(T,fresh.clock(r,ix,t))
    maxerr=np.maximum(maxerr,[abs(exact-state[:,:2]).max(),mass.max(),jump/(initial.sum()/v1)])
print("clock PASS 10 cases",maxerr)
