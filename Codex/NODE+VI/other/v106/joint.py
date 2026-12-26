"""三疗程共享一个患者噪声。独立核对稀疏因子与完整协方差。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from model import kl_divergence_standard_normal
from train import set_seed

set_seed(42)
torch.set_default_dtype(torch.float64)
n = 7
mu = torch.randn(n, requires_grad=True)
lv = torch.randn(n, requires_grad=True)
b = torch.randn(n-4, requires_grad=True)
L = (.5*lv).exp().diag()
L[4:,0] = b
q = torch.distributions.MultivariateNormal(mu,scale_tril=L)
p = torch.distributions.MultivariateNormal(torch.zeros(n),torch.eye(n))
reference = torch.distributions.kl_divergence(q,p)
actual = kl_divergence_standard_normal(mu[:4],lv[:4]) + kl_divergence_standard_normal(mu[4:],lv[4:]) + .5*b.square().sum()
diff = actual-reference
assert abs(diff.item())<1e-10
for g in torch.autograd.grad(diff,(mu,lv,b)):
    assert g.abs().max() < 1e-10
print("joint KL and gradients PASS",diff.item())
