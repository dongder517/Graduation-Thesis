"""合成输入验证缩放适用范围、模型嵌套初值及输注形状通路。"""
import numpy as np
from scipy.linalg import expm
cl,v1,v2,q=4.52,18.4,2.18,.063
k,u,v=cl/v1,q/v1,q/v2
K=np.array([[-k-u,v],[u,-v]])
def end(c,K):
    M=np.zeros((3,3))
    M[:2,:2]=c*K
    M[0,2]=1/3
    return expm(3*M)[:2,2]
def trajectory(c,infusion,normalized):
    A=end(c if infusion else 1,K)
    # 原速度为1。变换组从1线性连接到1/c，或从起始即为1/c。
    tau=t/c+((1-1/c)*(np.minimum(t,1)-np.minimum(t,1)**2/2) if normalized else 0)
    return np.array([(expm(c*K*s)@A)[0]/v1 for s in tau])
t=np.array([0.,1.,3.,9.,12.,32.,84.])
ref=trajectory(1,True,True)
for c in [0.8,1.25]:
    e=np.array([np.max(np.abs(trajectory(c,i,n)/ref-1)) for i,n in [(False,False),(False,True),(True,True)]])
    assert e[0]<1e-12 and min(e[1:])>1e-3
    print(c,e)

from pathlib import Path
import sys
import torch
import importlib.util
sys.path.insert(0,str(Path.cwd()))
from data_process import ARM, PROFILE
from model import NeuroPK_Phase2

assert ARM=="new" and __debug__
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
# 独立模块只在合成例中对比两个分支，避免改变被测实例的全局变量。
spec=importlib.util.spec_from_file_location("base_reference",Path.cwd()/"model.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.ARM="base"
torch.manual_seed(12)
ref=base.NeuroPK_Phase2().eval()
rng=torch.random.get_rng_state()
torch.manual_seed(12)
m=NeuroPK_Phase2().eval()
assert torch.equal(torch.random.get_rng_state(),rng)
assert sum(p.numel() for p in ref.parameters())-sum(p.numel() for p in m.parameters())==174
assert not hasattr(m.net,"gate")
x=torch.randn(3,m.net.static_encoder.tokenizer.weight.size(0)-1)
cl=torch.tensor([[50.,1.8,1.85,46.,1.],[68.,2.,1.94,90.,2.],[71.,1.6,1.9,87.,1.]])
if PROFILE=="reduced":
    cl=cl[:,[0,1,2,4]]
seg=torch.tensor([[[4400.,3.,0.],[0.,0.,0.],[0.,0.,0.]]]).repeat(3,1,1)
seg[2]=torch.tensor([[1000.,.5,2.],[3000.,2.,0.],[0.,0.,0.]])
idx=torch.arange(3)
tad=torch.tensor([0.,11.,150.])
def feed(net,s):
    return net((x,cl,s,idx,tad),0.)
torch.testing.assert_close(feed(m,seg),feed(ref,seg),rtol=1e-10,atol=1e-10)
p,r=m.net(x,cl,seg)
torch.testing.assert_close(r,torch.ones_like(r))
feed(m,seg).log().mean().backward()
assert m.net.velocity.weight.grad.abs().max()>0 and m.net.head.weight.grad.abs().max()>0
with torch.no_grad():
    m.net.velocity.weight.normal_()
    m.net.velocity.bias.normal_()
    m.net.head.weight.normal_(0,.03)
    p,r=m.net(x,cl,seg)
    assert torch.equal(r[0],r[1]) and not torch.equal(r[0],r[2])
    assert not torch.equal(p[0],p[1])
    a,b=m.net(x.flip(0),cl.flip(0),seg)
    torch.testing.assert_close(b,r)
    assert (b>0).all() and (b[:,0]==1).all()
    fresh=NeuroPK_Phase2().eval()
    fresh.load_state_dict(m.state_dict(),strict=True)
    scaled=seg.clone()
    scaled[:,:,0]*=1.25
    torch.testing.assert_close(feed(fresh,scaled),1.25*feed(m,seg),rtol=1e-10,atol=1e-10)
print(PROFILE,"E PASS")
