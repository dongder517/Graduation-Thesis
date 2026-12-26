"""合成验证，不接触患者、已有评价或权重。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import torch
from data_process import ARM,PROFILE
from model import NeuroPK_Phase2

assert ARM=="new" and __debug__
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(825)
m=NeuroPK_Phase2().eval()
net=m.net
x=torch.randn(8,net.head.in_features,requires_grad=True)
torch.testing.assert_close(m.omega,net.limit)
assert (m.omega>0).all()
original=net.head(x)
current=net.pk_residual(x)
torch.testing.assert_close(original,current)
for output in [original,current]:
    grad=torch.autograd.grad(output.sum(),(net.head.weight,net.head.bias))
    torch.testing.assert_close(grad[0],x.sum(0).expand(4,-1))
    torch.testing.assert_close(grad[1],torch.full((4,),8.))
with torch.no_grad():
    net.head.weight.normal_(0,.04)
    net.head.bias.normal_()
for factor in (.01,1.,1e4):
    z=x*factor
    y=net.pk_residual(z)
    w=net.head.weight
    s=net.limit
    b=net.head.bias
    explicit=2*s*torch.sigmoid(2*(z@w.T)/s)-s+b
    torch.testing.assert_close(y,explicit,atol=1e-12,rtol=1e-12)
    assert (abs(y-b)<=s+1e-12).all()
    torch.testing.assert_close(net.pk_residual(-z)+y,2*b.expand_as(y))
torch.autograd.gradcheck(net.pk_residual,(x,),eps=1e-6,atol=1e-5,rtol=1e-4)
fresh=NeuroPK_Phase2().eval()
fresh.load_state_dict(m.state_dict(),strict=True)
torch.testing.assert_close(fresh.net.pk_residual(x),net.pk_residual(x))
segments=torch.tensor([[[1800.,.5,1.5],[6200.,1.5,0.],[0.,0.,0.]]])
cl=torch.tensor([[49.,1.8,1.85,60.,1.]])
if PROFILE=="reduced":
    cl=cl[:,[0,1,2,4]]
t=torch.tensor([0.,1.,6.,14.,80.,146.])
idx=torch.zeros(len(t),dtype=torch.long)
static=torch.randn(1,net.static_encoder.tokenizer.weight.size(0)-1)
p=m((static,cl,segments,idx,t),0.)
scaled=segments.clone()
scaled[...,0]*=1.25
torch.testing.assert_close(fresh((static,cl,scaled,idx,t),0.),p*1.25)
assert p.isfinite().all() and (p>0).all()
print(PROFILE,"D bounds, gradients, reload, homogeneity PASS")
