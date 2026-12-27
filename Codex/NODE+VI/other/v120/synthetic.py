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
for arm in ("base","S","A"):
    model.ARM=arm
    set_seed(42)
    m=model.NeuroPK_Phase2().eval()
    if arm=="base":
        initial={k:x.clone() for k,x in m.state_dict().items()}
    assert all(torch.equal(p,initial[k]) for k,p in m.state_dict().items())
    with torch.no_grad():
        m.net.velocity.weight.normal_(0,.15)
        m.net.velocity.bias.normal_(0,.08)
        if arm=="S":
            m.net.velocity.weight[:5].zero_()
    _,r=m.net(static,cl,seg)
    loss=m(inputs,0.).log().sum()
    loss.backward()
    if arm=="S":
        assert torch.equal(r[:,:6],r[:1,:6].expand(3,-1))
        assert not m.net.velocity.weight.grad[:5].count_nonzero()
        assert m.net.velocity.weight.grad[5:].count_nonzero() and m.net.velocity.bias.grad[:5].count_nonzero()
    else:
        assert r[:,1:6].std(0).min()>0
    idx=torch.zeros(len(t),dtype=torch.long)
    tau=m.ode_solver.clock(r,idx,t)
    assert tau[0]==0 and (tau.diff()>0).all() and (tau[4]-tau[3])<3e-6
    for order in (None,3):
        eps,w=model.prior_samples(order)
        c=m(inputs,eps)
        p=model.prior_point(c,w,order is not None)
        w=w.double()/w.double().sum()
        ar=c@w
        gm=(c.log()@w).exp()
        assert (ar>=gm*(1-1e-12)).all()
        torch.testing.assert_close(p,ar if arm=="A" else gm)
    point,lo,hi=forecast(m,inputs)
    if arm=="base":
        assert diagnose(m,inputs)["n"]==len(t)
    torch.testing.assert_close(point,p)
print(PROFILE,"base/S/A synthetic checks passed")
