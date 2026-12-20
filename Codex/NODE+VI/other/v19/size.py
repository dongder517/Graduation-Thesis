"""Inspect the prior offset at fixed residuals from v19's code directory."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from model import NeuroPK_Phase2
from data_process import features, time_features

net = NeuroPK_Phase2().net.eval()
x = torch.zeros(2,len(features))
d = torch.zeros(2,len(time_features))
c = torch.tensor([[98.,40.,55.,1.97],[98.,40.,55.,1.576]])
par = net(x,d,c).exp()
torch.testing.assert_close(par[1]/par[0],torch.tensor([1.,.8,.8,.8]))
try:
    net(x,d,c*0)
except ValueError:
    print("PASS prior BSA scaling and domain check")
else:
    raise AssertionError
