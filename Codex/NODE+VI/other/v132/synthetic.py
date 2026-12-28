"""使用合成输入，在正式任务前检查初始化与数值分支。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from scipy.stats import norm
import numpy as np
import torch
import model
from data_process import features,PROFILE
from train import fit_base, set_seed
from main import warm,lockdown
from predict import forecast,predictive_interval
import pandas as pd

assert __debug__
set_seed(42)
warm()
torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
torch.optim.LBFGS([torch.nn.Parameter(torch.zeros(1))])
z=torch.zeros(2,81,dtype=torch.double)
a,b=predictive_interval(z,torch.ones(81,dtype=torch.double)/81,torch.tensor(.4,dtype=torch.double))
assert abs((a*b-1).numpy()).max()<1e-10
assert np.max(abs(.9*norm.cdf(a.log()/.4)+.1*norm.cdf(a.log()/1.6)-.025))<1e-9
from blind import diagnose
np.polynomial.hermite_e.hermegauss(5)
np.quantile([1,2],.95)
lockdown()
static=torch.randn(3,len(features))
cl=torch.tensor([[52.,1.81,1.79,65.,1.],[41.,1.67,1.6,90.,2.],[70.,2.,1.9,75.,2.]])
if PROFILE=="reduced":
    cl=cl[:,[0,1,2,4]]
seg=torch.tensor([[[5700.,3.,0.],[0.,0.,0.],[0.,0.,0.]]]).repeat(3,1,1)
t=torch.tensor([0.,6.,12.,16.,16.000001,16.000002,32.,150.,270.],dtype=torch.double)
ix=torch.arange(len(t))%3
inputs=(static,cl,seg,ix,t)
for arm in ("base","D","X"):
    model.ARM=arm
    set_seed(42)
    m=model.NeuroPK_Phase2(completed=False).eval()
    if arm=="base":
        initial={k:x.clone() for k,x in m.state_dict().items()}
    assert all(torch.equal(p,initial[k]) for k,p in m.state_dict().items())
    with torch.no_grad():
        for layer in [m.net.velocity,m.net.head,m.net.gate]:
            layer.weight.normal_(0,.08)
            layer.bias.normal_(0,.05)
    # 主动赋予受限行非零值，检查前向确实屏蔽，反向无梯度。
    loc,r=m.net(static,cl,seg)
    loss=m(inputs,0.).log().sum()
    loss.backward()
    assert r[:,1:6].std(0).min()>0
    assert m.net.velocity.weight.grad[:5].count_nonzero()
    assert m.net.head.weight.grad[:2].count_nonzero()
    assert m.net.head.weight.grad[2:].count_nonzero()
    assert m.net.gate.bias.grad.count_nonzero()
    if arm in ("D","X"):
        from main import check_structure
        check_structure(m,inputs,loc,r,arm)
        if arm=="D":
            assert m.net.head.weight.grad[2:].sum(0).abs().max()<1e-6
    if arm=="X":
        solver=m.ode_solver
        solver.attach()
        with torch.no_grad():
            grid=torch.linspace(0.,320.,32001,dtype=torch.double)
            ids=torch.zeros_like(grid,dtype=torch.long)
            ref=solver.clock(r,ids,grid,loc[:,None])
            for j,(start,end) in enumerate([(0.,8.),(8.,16.),(16.,64.),(64.,float("inf"))]):
                for sign in [-1.,1.]:
                    solver.adjust.zero_()
                    solver.adjust[0,j]=2.*sign
                    shifted=solver.clock(r,ids,grid,loc[:,None])
                    other=(grid<=start)|(grid>=end)
                    assert torch.equal(shifted[other],ref[other])
                    assert (shifted.diff()>0).all() and (shifted-ref).abs().max()>0
            solver.adjust[0].copy_(torch.tensor([.35,-.35,.4,-.4]))
            solver.adjust[1].copy_(torch.tensor([.45,.45,-.15,-.15]))
            marker=solver.marker(loc[:,None])[0]
            factors=(solver.adjust[0]+marker*solver.adjust[1]).tanh()
            speed=torch.zeros_like(grid)
            for j,(left,right,lo,hi) in enumerate([(0,8,0,4),(8,16,4,5),(16,64,5,7)]):
                x=(grid-left)/(right-left)
                rr=r[0,lo:hi+1].double().min()
                speed+=factors[j]*rr*torch.where((x>0)&(x<1),(2*torch.pi*x).sin(),0.)
            speed+=factors[3]*r[0,7:].double().min()*(1-torch.exp(-(grid-64.).clamp_min(0.)/64.))
            numeric=torch.cumulative_trapezoid(speed,grid)
            exact=(solver.clock(r,ids,grid,loc[:,None])-ref)[1:]
            assert torch.max(abs(numeric-exact))<2e-5
            slope=loc[:,None].clone()
            slope[:,:,0]+=.7
            other=(solver.clock(r,ids,grid,slope)-ref)[1:]
            assert (other-exact).abs().max()>1e-3
        assert model.NeuroPK_Phase2().load_state_dict(m.state_dict()).missing_keys==[]
    idx=torch.zeros(len(t),dtype=torch.long)
    tau=m.ode_solver.clock(r,idx,t,loc[:,None])
    assert tau[0]==0 and (tau.diff()>0).all() and (tau[4]-tau[3])<3e-6
    for order in (None,3):
        eps,w=model.prior_samples(order)
        def calc(segments):
            return m((static,cl,segments,ix,t),eps)
        c=calc(seg)
        split=seg.clone()
        split[:,0]=torch.tensor([3800.,2.,1.])
        split[:,1]=torch.tensor([1900.,1.,0.])
        torch.testing.assert_close(calc(split),c,rtol=1e-6,atol=1e-10)
        p=model.prior_point(c,w,order is not None)
        w=w.double()/w.double().sum()
        gm=(c.log()@w).exp()
        torch.testing.assert_close(p,gm)
    point,lo,hi=forecast(m,inputs)
    if arm=="X":
        assert diagnose(m,inputs)["n"]==len(t)
    torch.testing.assert_close(point,p)
print(PROFILE,"base/D/X synthetic checks passed")
