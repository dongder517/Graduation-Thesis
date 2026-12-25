"""Check transformed training priors against the independent new-course prior."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from train import combine_effects
from model import NeuroPK_Phase2, prior_samples
import torch
torch.set_num_threads(1)
torch.manual_seed(182)
n=200000
net=NeuroPK_Phase2()
target=torch.tensor([.042754+.059220,.037696,.088392,.152580])
torch.testing.assert_close(net.omega.square(),target)
u=torch.randn(n,1,4)
idx=torch.arange(n)
a,b=[combine_effects(u,torch.randn(n,1,1),idx)[:,0]*net.omega for _ in range(2)]
prior=prior_samples(n)[0]*net.omega
for source in [a,b,prior]:
    torch.testing.assert_close(torch.cov(source.T),torch.diag(target),atol=.002,rtol=.01)
cross=(a.T@b)/n
expected=torch.diag(target)
expected[0,0]=.042754
torch.testing.assert_close(cross,expected,atol=.002,rtol=.01)
print("PASS shared and occasion variances",cross.diag(),torch.cov(prior.T).diag())
