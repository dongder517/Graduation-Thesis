"""Verify the clinical shift penalty, including the unpenalized mean."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import torch
from model import NeuroPK_Phase2
from data_process import features
torch.manual_seed(42)
net=NeuroPK_Phase2().double().eval()
data=(torch.randn(8,len(features),dtype=torch.double),
      torch.tensor([[98.,40.,60.,1.97]]*8,dtype=torch.double),
      torch.tensor([[[12000.,3.,0.]]]*8,dtype=torch.double),torch.arange(8),torch.arange(8.))
with torch.no_grad():
    net.net.head.weight.normal_(std=.03)
p,a=net(data,0.,regularize=True)
torch.testing.assert_close(p,net(data,0.))
assert a.item()>0
loc=net.net(*data[:2])
torch.testing.assert_close(a,.5*(loc.var(0,unbiased=False)/net.omega.square()).sum())
g,b=torch.autograd.grad(a,(net.net.head.weight,net.net.head.bias))
assert g.norm().item()>0 and b.abs().max().item()<1e-10
print("PASS common shift invariance and gradient")
