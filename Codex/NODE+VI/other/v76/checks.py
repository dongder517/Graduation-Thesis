"""Check telescoping, identity, non-increase and dose proportionality."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import torch
from model import NeuroPK_Phase2
from predict import decay_basis
from data_process import features
torch.manual_seed(42)
net=NeuroPK_Phase2()
x=torch.zeros(1,len(features))
clin=torch.tensor([[98.,40.,57.,1.97]])
dose=torch.tensor([[[3000.,.5,3.],[9000.,3.,0.]]])
t=torch.arange(0,600,.25)
idx=torch.zeros(len(t),dtype=torch.long)
p,b=decay_basis(net,(x,clin,dose,idx,t))
assert torch.all(b>=0)
torch.testing.assert_close(b[:,1:].sum(1),p[0]-p)
coef=torch.linspace(-1,1,b.size(1),dtype=b.dtype)
z=p+b@coef
assert torch.all(z[1:]-z[:-1]<1e-6)
a,d=decay_basis(net,(x,clin,dose*torch.tensor([2,1,1]),idx,t))
torch.testing.assert_close(a+d@coef,z+torch.log(torch.tensor(2.)),atol=1e-6,rtol=1e-6)
print("PASS 2400 points, bounds and dose scaling")
with torch.no_grad():
    changed=clin.clone()
    changed[:,3]*=.8
    multiplier=(net.net.typical(changed)-net.net.typical(clin)).exp()
    torch.testing.assert_close(multiplier,torch.tensor([[1.,.8,.8,.8]]))
print("PASS BSA response")
