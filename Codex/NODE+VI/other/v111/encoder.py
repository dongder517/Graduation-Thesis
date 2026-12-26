"""独立核对训练后验编码器的分组、导数、排列不变性和保存边界。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import torch
from train import PosteriorEncoder, set_seed
from predict import WEIGHTS

set_seed(42)
m=PosteriorEncoder().double()
for layer in [m.patient,m.occasion]:
    torch.nn.init.normal_(layer[-1].weight)
y=torch.randn(8,2,dtype=torch.double,requires_grad=True)
c=torch.tensor([0,0,1,2,2,2,3,3])
p=torch.tensor([0,0,1,1])
a=m(y,c,p)
order=torch.randperm(8)
b=m(y[order],c[order],p)
torch.testing.assert_close(a,b)
torch.testing.assert_close(a[0][0][0],m(y[:3],c[:3],p[:2])[0][0][0])
grad,=torch.autograd.grad(a[0][0][0].sum(),y)
assert (grad[3:]==0).all() and grad[:3].abs().max()>0
for state, _ in torch.load(WEIGHTS,weights_only=True):
    assert not any(k.startswith(("patient.","occasion.","obs.")) for k in state)
print("PASS pooling, cross-patient gradients, inference state",sum(x.numel() for x in m.parameters()))
