from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import torch
from model import prior_samples, correlate_effects
from train import combine_effects, set_seed

set_seed(42)
u=torch.randn(2,200000,4)
v=torch.randn(3,200000,1)
z=combine_effects(u,v,torch.tensor([0,0,1]))
def corr(x):
    return torch.corrcoef(x[:,:2].T)[0,1].item()
subject=corr(correlate_effects(u,False)[0])
course=corr(z[0])
prior=corr(prior_samples(200000)[0])
print("subject, course, prior", subject,course,prior)
assert abs(subject-.755352)<.012
assert abs(course-.560184)<.012
assert abs(prior-.560184)<.012
torch.testing.assert_close(z[0,:,1:],z[1,:,1:])
print("PASS")
