"""Run inside the v17 core directory."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))

import torch
from torch.distributions import Normal, kl_divergence
from train import combine_effects, set_seed
from data_process import _cfg, SEED
from model import kl_divergence_standard_normal, reparameterize

set_seed(SEED)
for d in [1,4]:
    m,l=torch.randn(5,d),torch.randn(5,d)
    truth=kl_divergence(Normal(m,(l/2).exp()),Normal(torch.zeros_like(m),torch.ones_like(m)))
    torch.testing.assert_close(kl_divergence_standard_normal(m,l),truth.sum(-1))
u=reparameterize(torch.zeros(2,4),torch.zeros(2,4),200000)
v=reparameterize(torch.zeros(3,1),torch.zeros(3,1),200000)
z=combine_effects(u,v,torch.tensor([0,0,1]))
rho=_cfg["cl_variances"][0]/sum(_cfg["cl_variances"])
cov=torch.cov(z[...,0])
print("CL",cov,"target",rho)
target=torch.eye(3)
target[0,1]=target[1,0]=rho
torch.testing.assert_close(cov,target,atol=.015,rtol=0)
torch.testing.assert_close(z[0,:,1:],z[1,:,1:])
print("PASS Gaussian KL, hierarchy")
