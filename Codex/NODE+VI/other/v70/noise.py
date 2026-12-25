"""Check the original-scale likelihood and its gradients."""
import torch
from train import reconstruction
y=torch.tensor([.03,2.,108.],dtype=torch.double)
m=torch.tensor([[.05,.01],[1.,3.],[88.,135.]],dtype=torch.double,requires_grad=True)
z=torch.tensor([-2.,-.8],dtype=torch.double,requires_grad=True)
a,b=z.exp()
normal=torch.distributions.StudentT(4.,m,torch.sqrt(a*a+(m*b)**2))
unit=torch.distributions.StudentT(4.)
expected=-normal.log_prob(y[:,None]).mean(1).sum()+len(y)*unit.log_prob(torch.tensor(0.)).double()
torch.testing.assert_close(reconstruction(m,y,z),expected,atol=1e-6,rtol=1e-6)
assert torch.autograd.gradcheck(reconstruction,(m,y,z))
print("PASS heteroscedastic likelihood")
