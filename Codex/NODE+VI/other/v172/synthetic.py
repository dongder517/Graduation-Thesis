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
for arm in ("base","D","X","N"):
    model.ARM=arm
    set_seed(42)
    m=model.NeuroPK_Phase2().eval()
    if arm=="base":
        initial={k:x.clone() for k,x in m.state_dict().items()}
    assert all(torch.equal(p,initial[k]) for k,p in m.state_dict().items() if k!="net.projection")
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
    if arm=="N":
        assert m.net.projection.count_nonzero()==0
        torch.testing.assert_close(m(inputs,0.),before,rtol=0,atol=0)
        m.net.learn_projection=True
        trial=m.net(static,cl,seg)[0][:,1]
        b=(cl[:,1].double()/1.97).log()
        centered=b-b.mean()
        assert abs(centered@(trial.double()-b))<1.e-6
        assert abs(trial.mean()-loc[:,1].mean())<1.e-6
        torch.autograd.grad(trial.square().sum(),m.net.head.weight)
        m.net.freeze_projection(static,cl)
        for row in range(len(cl)):
            one=m.net(static[row:row+1],cl[row:row+1],seg[row:row+1])[0][0,1]
            torch.testing.assert_close(one,trial[row],rtol=1e-6,atol=1e-6)
        loc,r=m.net(static,cl,seg)
    loss=m(inputs,0.).log().sum()
    loss.backward()
    assert r[:,1:6].std(0).min()>0
    assert m.net.velocity.weight.grad[:5].count_nonzero()
    assert m.net.head.weight.grad[:2].count_nonzero()
    assert m.net.head.weight.grad[2:].count_nonzero()
    assert m.net.gate.bias.grad.count_nonzero()
    if arm in ("D","X","N"):
        from main import check_structure
        check_structure(m,inputs,loc,r,arm)
        if arm=="D":
            assert m.net.head.weight.grad[2:].sum(0).abs().max()<1e-6
    if arm in ("X","N"):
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
    if arm in ("X","N"):
        assert diagnose(m,inputs)["n"]==len(t)
    torch.testing.assert_close(point,p)
    if arm=="X": old_x=point.clone()
print(PROFILE,"base/D/X/N synthetic checks passed")

import train
# 用完整 decision_loss 核对旧式回退和新项偏导，命中项单独消去。
d=torch.tensor([-4.,-1.,-.03,0.,.03,1.,4.],dtype=torch.double,requires_grad=True)
y=torch.ones_like(d)
b=np.log(2.)
w=.25*b
hit=((b-d)/w).sigmoid()-((-b-d)/w).sigmoid()
for name in ["base","D","X","N"]:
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
    if name in ("N","D"): torch.testing.assert_close(actual,old,rtol=0,atol=0)
    if name=="X": torch.testing.assert_close(g,-g.flip(0))
print("log-ratio gradient PASS")

# Exact prior moment checks on independent patient and occasion axes
for mode in ['X','N']:
    model.ARM=mode
    train.ARM=mode
    sb,sw=model._cfg['cl_variances']
    sv=model._cfg['model']['distribution_variances'][0]
    c=.29/(.11*1.34)**.5
    for order in [None,3,5]:
        z,w=model.prior_samples(order)
        z=z.double()
        w=w.double()/w.double().sum()
        cov=z.T@(w[:,None]*z)
        exp=torch.eye(4,dtype=torch.double)
        exp[0,1]=exp[1,0]=c*(sb/(sb+sw))**.5
        torch.testing.assert_close(cov,exp,atol=3e-7,rtol=1e-6)
    I=torch.eye(6,dtype=torch.double)
    pat=I[None,:,:4]
    occ=torch.stack([I[:,4],I[:,5]])[:,:,None]
    zz=train.combine_effects(pat,occ,torch.tensor([0,0]))
    cl=zz[:,:,0]*(sb+sw)**.5
    vc=zz[:,:,1]*sv**.5
    np.testing.assert_allclose(cl@cl.T,[[sb+sw,sb],[sb,sb+sw]],atol=1e-12)
    np.testing.assert_allclose(cl@vc.T,c*(sb*sv)**.5,atol=1e-12)
    np.testing.assert_allclose(vc@vc.T,sv,atol=1e-12)
    print(mode,'moments passed')

q=torch.tensor([.25,.5,.5001,1.,1.999,2.,4.],dtype=torch.double)
assert ((q>.5)&(q<2)).sum()==3
yy=torch.ones_like(q)
inputs_d=q.log().requires_grad_(True)
for wt_test in [None,torch.full_like(q,1/len(q))]:
    train.ARM="D"
    loss_d=train.decision_loss(q,yy)
    train.ARM="N"
    if "patient_weights" in vars(train):
        v=train.decision_loss(inputs_d.exp(),yy,wt_test)
        train.ARM="D"
        ref=train.decision_loss(inputs_d.exp(),yy,wt_test)
        torch.testing.assert_close(v,ref)
        torch.testing.assert_close(torch.autograd.grad(v,inputs_d)[0],torch.autograd.grad(ref,inputs_d)[0])
    else:
        v=train.decision_loss(q,yy)
    torch.testing.assert_close(loss_d,v)
print("relative risk, cutoff and D equivalence PASS")

train.ARM="N"
idx=torch.tensor([0,0,2,1])
plan=seg.clone()
plan[1,0]=torch.tensor([4000.,2.,1.])
plan[1,1]=torch.tensor([1700.,1.,0.])
ww=train.protocol_weights(plan,idx)
torch.testing.assert_close(ww[-1],ww.new_tensor(1/(1+np.sqrt(3))))
torch.testing.assert_close(ww.sum(),ww.new_tensor(1.))
torch.testing.assert_close(train.protocol_weights(plan,idx.flip(0)),ww.flip(0))
torch.testing.assert_close(train.protocol_weights(seg,idx),ww.new_full((4,),.25))
ls=torch.tensor([1.,2.,3.,4.],dtype=torch.double)
torch.testing.assert_close(train.aggregate(ls,ww),2*(1-ww[-1])+4*ww[-1])
torch.testing.assert_close(train.decision_loss(ls,torch.ones_like(ls),ww),
    sum(w*train.decision_loss(t[None],torch.ones_like(t[None])) for t,w in zip(ls,ww)))
print("protocol weights PASS")

mass=torch.tensor([.3,.7],dtype=torch.double)
vals=torch.tensor([1.3,3.7],dtype=torch.double,requires_grad=True)
r=train.tilted_mean(vals,mass)
torch.testing.assert_close(r,(mass@vals.exp()).log())
torch.testing.assert_close(torch.autograd.grad(r,vals)[0],mass*vals.exp()/(mass@vals.exp()))
same=torch.tensor([4.,4.],dtype=torch.double)
torch.testing.assert_close(train.tilted_mean(same,mass),same[0])
assert train.tilted_mean(1000*same,mass).isfinite()
from data_process import split_and_normalize,QUERY
try:
    split_and_normalize(pd.DataFrame(columns=QUERY+['era']),None)
except ValueError as ex:
    assert '只接受' in str(ex)
else:
    raise RuntimeError("查询接受了时期列")
print("era objective, analytic gradient and blocked query PASS")
