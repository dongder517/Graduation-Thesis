"""Integrate low-order polynomials and compare with exact Gaussian moments."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import torch
from model import prior_samples
for order in [None,3]:
    x,w=prior_samples(order)
    assert (w>0).all()
    torch.testing.assert_close(w.sum(),torch.tensor(1.))
    torch.testing.assert_close(w@x,torch.zeros(4))
    torch.testing.assert_close(x.T@(w[:,None]*x),torch.eye(4))
    torch.testing.assert_close(w@(x**3),torch.zeros(4))
    if order:
        torch.testing.assert_close(w@(x**4),3*torch.ones(4))
        torch.testing.assert_close(w@(x**5),torch.zeros(4))
        torch.testing.assert_close(w@x.square().prod(1),torch.tensor(1.))
print("PASS Gaussian cubature moments")
