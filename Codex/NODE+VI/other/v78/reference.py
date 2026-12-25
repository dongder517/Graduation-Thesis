"""Integrate a fixed baseline disposition over observed development exposures, no labels used in integration."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load
from data_process import split_and_normalize, create_inputs
from model import NeuroPK_Phase2,prior_samples
torch.set_num_threads(1)
d=load()
q=split_and_normalize(d,d.drop(columns="MTX"))[1]
net=NeuroPK_Phase2().eval()
def gh(n):
    a,w=np.polynomial.hermite_e.hermegauss(n)
    z=torch.tensor(a,dtype=torch.float32)
    p=torch.tensor(w/w.sum(),dtype=torch.float32)
    return torch.cartesian_prod(z,z,z,z),torch.cartesian_prod(p,p,p,p).prod(1)
with torch.no_grad():
    def eval_rule(z,w):
        # split by observation rows to limit memory
        v=[]
        for j in range(0,len(q),256):
            x=create_inputs(q.iloc[j:j+256])
            v.extend((net(x,z)@w).numpy())
        return np.array(v)
    ref=eval_rule(*gh(5))
    for n in (8,64):
        x=prior_samples(n)[0]
        out=eval_rule(x,torch.ones(n)/n)
        print(n,"moment",torch.max(abs(x.T@x/n-torch.eye(4))).item(),"relative",np.quantile(abs(out/ref-1),[.5,.95,.99]))
    for name,(x,w) in [("axis",(torch.cat([2*torch.eye(4),-2*torch.eye(4)]),torch.ones(8)/8)),("GH3",gh(3))]:
        out=eval_rule(x,w)
        print(name,"moment",torch.max(abs(x.T@(w[:,None]*x)-torch.eye(4))).item(),"relative",np.quantile(abs(out/ref-1),[.5,.95,.99]))
