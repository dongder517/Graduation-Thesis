"""Check the chain rule of the training-scale positive geometric center."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from model import prior_samples
import torch
eps,w=prior_samples()
w=w.double()
torch.testing.assert_close(w.sum(),torch.tensor(1.,dtype=w.dtype))
u=torch.linspace(-6,6,96,dtype=torch.float64).exp().reshape(-1,8).requires_grad_()
g=(u.log()@w).exp()
deriv=torch.autograd.grad(g.sum(),u)[0]
torch.testing.assert_close(deriv,g[:,None]*w/u)
assert torch.autograd.gradcheck(lambda x:(x.log()@w).exp(),(u,))
print("PASS geometric population risk gradient")
