"""仅合成测试，独立 DOP853 正向和中心差分。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from data_process import ARM,PROFILE,features
from model import DifferentiableTwoCompSolver, FTDispositionEncoder, EliminationFlow,propagate

torch.set_num_threads(1)
torch.manual_seed(123)
torch.set_default_dtype(torch.float64)


def start_state(pk,seg):
    c,v,b,q = pk
    k,u,w=c/v,q/v,q/b
    matrix=np.array([[-k-u,w],[u,-w]])
    initial=np.zeros(2)
    for dose,h,lag in seg:
        if dose:
            augmented=np.zeros((3,3))
            augmented[:2,:2]=matrix
            augmented[0,2]=dose/h
            initial+=expm(matrix*lag) @ expm(augmented*h)[:2,2]
    return initial,np.array([*initial,k,u,w]),matrix


def audit_b():
    solver=DifferentiableTwoCompSolver()
    grid=solver.knots.numpy()
    times=np.unique(np.r_[grid,0.001,3.7,6.11,13.1,82.8,120.,315.,600.])
    seg=np.array([[1700.,.5,3.4],[5000.,2.,1.8],[600.,.4,0.]])
    rng=np.random.default_rng(20261226)
    errors=np.zeros(6)
    for case in range(10):
        pk=np.exp(rng.uniform(np.log([1.2,8.,.8,.01]),np.log([14.,38.,8.,.8])))
        initial,x,matrix=start_state(pk,seg)
        rates=np.ones_like(grid) if case==0 else np.r_[1.,np.exp(rng.uniform(-1,1,len(grid)-1))]
        if case==1:
            rates[1:]=np.exp(np.where(np.arange(9)%2==0,-1.,1.))
        t=torch.from_numpy(times)
        knots=solver.knots
        data=torch.from_numpy(x)[None,None,:].repeat(len(t),1,1)
        speed=torch.from_numpy(rates).expand(len(t),-1)
        a1,_,z=propagate(data,speed,t,knots,audit=True)
        half,_,zz=propagate(data,speed,t,knots,refine=2,audit=True)
        state=torch.stack([a1[:,0],z[:,0,0]],1).numpy()
        finer=torch.stack([half[:,0],zz[:,0,0]],1).numpy()
        assert min(z[...,2].min(),zz[...,2].min())>=-1e-10
        mass=np.abs(state.sum(1)+z[:,0,1].numpy()-initial.sum())/initial.sum()
        assert mass.max()<1e-9
        def rhs(time,y):
            c1,c2=y[0]/pk[1],y[1]/pk[2]
            exchange=pk[3]*(c1-c2)
            return [-np.interp(time,grid,rates)*pk[0]*c1-exchange,exchange]
        reference=[initial]
        for a,b in zip(times,times[1:]):
            s=solve_ivp(rhs,(a,b),reference[-1],method="DOP853",rtol=1e-12,atol=1e-13)
            assert s.success
            reference.append(s.y[:,-1])
        reference=np.asarray(reference)
        if case==0:
            const=np.array([expm(matrix*v)@initial for v in times])
            np.testing.assert_allclose(state,const,rtol=1e-7,atol=1e-8)
        np.testing.assert_allclose(state,reference,rtol=1e-7,atol=1e-8)
        np.testing.assert_allclose(state,finer,rtol=1e-7,atol=1e-8)
        def forward(p,r,tt):
            return solver(p,torch.from_numpy(seg)[None],torch.zeros(len(tt),dtype=torch.long),tt,r)
        p=torch.from_numpy(pk).log()[None,None].requires_grad_()
        r=torch.from_numpy(rates)[None].requires_grad_()
        y=forward(p,r,t)[:,0].detach().numpy()
        np.testing.assert_allclose(y,reference[:,0]/pk[1],rtol=1e-7,atol=1e-8)
        jump=0.
        for side in [-1,1]:
            tt=(knots+side*1e-8).clamp_min(0)
            delta=forward(p,r,tt)-forward(p,r,knots)
            jump=max(jump,float(delta.detach().abs().max()/(initial.sum()/pk[1])))
        assert jump<1e-6
        tt=torch.tensor([.22,5.91,14.3,55.,310.])
        torch.autograd.gradcheck(lambda pp,rr:forward(pp,rr,tt),(p,r),eps=1e-6,
                                 atol=2e-5,rtol=2e-4,fast_mode=False)
        errors=np.maximum(errors,[abs(state-reference).max(),abs(state-finer).max(),
                                  mass.max(),abs(y-reference[:,0]/pk[1]).max(),jump,
                                  abs(state[0]-initial).max()])
    print("B PASS 10 cases [DOP amount, half-step, relative mass, concentration, jump, initial]",errors)


def audit_a():
    net=FTDispositionEncoder(len(features)).eval()
    static=torch.randn(3,len(features))
    clinical=torch.tensor([[39.,1.8,1.65,46.,1.],[75.,1.8,2.,78.,2.],[52.,2.1,2.,93.,1.]])
    if PROFILE=="reduced":
        clinical=clinical[:,[0,1,2,4]]
    segments=torch.tensor([[[4500.,2.,0.],[0.,0.,0.],[0.,0.,0.]]]).repeat(3,1,1)
    pred,_=net(static,clinical,segments)
    torch.testing.assert_close(pred,net.typical(clinical))
    assert net.gamma.item()==0 and net.head.bias[1].item()==0
    pred[0,1].backward()
    torch.testing.assert_close(net.gamma.grad,(clinical[0,1]/1.97).log())
    assert net.head.bias.grad[1]==1 and net.head.weight.grad[1].abs().max()==0
    with torch.no_grad():
        net.head.weight.normal_()
        net.head.bias[1]=.13
        net.gamma.fill_(.28)
        segments[1,0,:2]=torch.tensor([12000.,6.])
        a=net(static,clinical,segments)[0][:,1]
        assert a[0]==a[1]
        torch.testing.assert_close(a,np.log(18.4)+1.28*(clinical[:,1]/1.97).log()+.13)
        fresh=FTDispositionEncoder(len(features)).eval()
        fresh.load_state_dict(net.state_dict(),strict=True)
        torch.testing.assert_close(fresh(static,clinical,segments)[0][:,1],a)
    print("A PASS",PROFILE,"initial, slope gradient, fixed BSA invariance, reload")


if __name__=="__main__":
    if ARM=="B":
        audit_b()
    elif ARM=="A":
        audit_a()
