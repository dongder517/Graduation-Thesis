"""Check that every fitted multiplier preserves the initial PK concentration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from model import NeuroPK_Phase2
from data_process import features
from predict import decay_basis, log_anchor
torch.manual_seed(42)
m=NeuroPK_Phase2()
clinical=torch.tensor([[32.,35.,63.,1.81,94.,2.],[130.,43.,42.,1.94,58.,1.]])
x=torch.randn(2,len(features))
dose=torch.tensor([[[3800.,1.,2.],[8000.,2.,0.]],[[12500.,3.,0.],[0.,0.,0.]]])
t=torch.arange(0.,600.,.25)
u=(x,clinical,dose,torch.arange(2).repeat_interleave(len(t)),t.repeat(2))
p,b=decay_basis(m,u)
torch.testing.assert_close(p,log_anchor(m,u))
assert torch.all(b[::len(t),2:].abs()<1e-6)
torch.testing.assert_close(b[:,2:].sum(1).view(2,-1),p.view(2,-1)[:,:1]-p.view(2,-1),rtol=1e-5,atol=1e-6)
for _ in range(12):
    beta=torch.randn_like(m.correction).clamp(max=1.)
    beta[1]=-beta[1].abs()
    h=(p+b@beta).view(2,-1)
    assert h.diff(dim=1).max()<1e-6 and torch.isfinite(h.exp()).all()
    torch.testing.assert_close(h[:,0],p[::len(t)]+beta[0],atol=1e-6,rtol=1e-6)
print("PASS PK origin and monotonicity")
assert (b>=0).all() and (b[:,1]<=1).all()
torch.testing.assert_close(b[:,1].view(2,-1),1-(p.view(2,-1)-p[::len(t),None]).exp(),atol=1e-6,rtol=1e-6)
grid=torch.tensor([0.,1.,2.,4.,8.,16.,32.,64.,128.,256.])
u=(x[:1],clinical[:1],dose[:1],torch.zeros(10,dtype=torch.long),grid)
p,b=decay_basis(m,u)
rates=torch.diff(p)
tot=b[:,2:].view(10,2,-1).sum(1)
for j in range(9):
    expected=torch.zeros(10,dtype=p.dtype)
    expected[j:j+2]=-rates[j]/2
    torch.testing.assert_close(tot[j+1]-tot[j],expected,atol=1e-6,rtol=1e-6)
print("PASS nonnegative basis and exact area on each interval")
