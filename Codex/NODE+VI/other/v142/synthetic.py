"""使用合成输入，在正式任务前检查初始化与数值分支。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from scipy.stats import norm
import numpy as np
import torch
import model
from data_process import features,PROFILE
from train import set_seed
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
for ratio in (.01,.5,1.,2.,5.):
    d=torch.tensor(np.log(ratio),dtype=torch.double,requires_grad=True)
    z=torch.where(d<0,d,d.exp()-1)
    loss=(z.square()+.05**2).sqrt()-.05
    grad=torch.autograd.grad(loss,d)[0]
    zz=np.log(ratio) if ratio<1 else ratio-1
    target=zz/np.sqrt(zz**2+.05**2)*(1 if ratio<1 else ratio)
    assert abs(grad.item()-target)<1.e-10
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
    # 主动赋予非零值，检查受限投影、梯度与给药响应。
    loc,r=m.net(static,cl,seg)
    if arm=="D":
        before=m(inputs,0.).detach()
    if arm=="X":
        torch.testing.assert_close(m(inputs,0.),before,rtol=0,atol=0)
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
        net=m.net
        net.attach()
        net.eval()
        a=net.adapt
        assert torch.equal(net.adapt_rates(r,loc,cl),r.double())
        def curve():
            rates=net.adapt_rates(r,loc,cl)
            return m.ode_solver.clock(rates,ix,t)
        ref=curve()
        for j in range(len(a)):
            with torch.no_grad():
                a[j]=.4
                rr=net.adapt_rates(r,loc,cl)
                assert (rr>0).all()
                ratio=rr/r
                assert ratio.min()>=.5 and ratio.max()<=2.
                new=curve()
                assert torch.equal(new[t<=0.],ref[t<=0.])
                assert (new[t>0.]-ref[t>0.]).abs().max()>1.e-5
                if j>=2:
                    offset=net.typical(cl)[:,0]-net.baseline[0]
                    assert torch.equal((ratio[:,1]-1).sign(),offset.sign())
                    assert torch.equal((ratio[:,4]-1).sign(),-offset.sign())
                    torch.testing.assert_close(new[t>=16],ref[t>=16],atol=1.e-11,rtol=0.)
                else:
                    assert torch.equal(new[t<=16],ref[t<=16])
                a[j]=0.
        g=torch.autograd.grad(curve().sum(),a)[0]
        for j in range(len(a)):
            with torch.no_grad():
                a[j]=1.e-5
                hi=curve().sum()
                a[j]=-1.e-5
                lo=curve().sum()
                a[j]=0.
                torch.testing.assert_close(g[j],(hi-lo)/2.e-5,rtol=1.e-6,atol=1.e-7)
        assert model.NeuroPK_Phase2().load_state_dict(m.state_dict()).missing_keys==[]
    idx=torch.zeros(len(t),dtype=torch.long)
    tau=m.ode_solver.clock(r,idx,t)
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

import train
# 用完整 decision_loss 核对旧式回退和新项偏导，命中项单独消去。
d=torch.tensor([-4.,-1.,-.03,0.,.03,1.,4.],dtype=torch.double,requires_grad=True)
y=torch.ones_like(d)
b=np.log(2.)
w=.25*b
hit=((b-d)/w).sigmoid()-((-b-d)/w).sigmoid()
for name in ["base","D","X"]:
    train.ARM=name
    z=d if name=="X" else d.exp()-1
    actual=train.decision_loss(d.exp(),y)
    expected=((z*z+.05**2).sqrt()-.05+1-hit).mean()
    torch.testing.assert_close(actual,expected)
    g=torch.autograd.grad((actual+hit.mean())*len(d),d,retain_graph=True)[0]
    torch.testing.assert_close(g,z/(z*z+.05**2).sqrt()*(1 if name=="X" else d.exp()))
    def value(x):
        return train.decision_loss(x.exp(),y)
    delta=1.e-5*torch.eye(len(d),dtype=d.dtype)
    numeric=torch.stack([(value(d+e)-value(d-e))/2.e-5 for e in delta])
    torch.testing.assert_close(torch.autograd.grad(actual,d)[0],numeric)
    if name=="base": old=actual.detach()
    if name=="D": torch.testing.assert_close(actual,old,rtol=0,atol=0)
    if name=="X": torch.testing.assert_close(g,-g.flip(0))
print("log-ratio gradient PASS")
