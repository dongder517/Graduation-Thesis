"""Compare population prediction against an independent weighted geometric mean."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import torch
import numpy as np
from scipy.stats import gmean
from predict import prior_mean
from data_process import features
from model import NeuroPK_Phase2,prior_samples
net=NeuroPK_Phase2().eval()
u=(torch.zeros(1,len(features)),torch.tensor([[104.,39.,55.,1.8,71.,2.]]),
   torch.tensor([[[8200.,3.,0.]]]),torch.zeros(11,dtype=torch.long),torch.linspace(0,340,11))
x,w=prior_samples(3)
with torch.no_grad():
    a=net(u,x).double().numpy()
g=prior_mean(net,u).numpy()
np.testing.assert_allclose(g,gmean(a,axis=1,weights=w.double().numpy()),rtol=1e-12)
assert np.all(np.diff(g)<=0.)
print("PASS weighted geometric mean")
