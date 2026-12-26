"""Check AM/GM gap in the transfer of a population PK model before neural fitting."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load
from data_process import create_inputs, split_and_normalize
from model import NeuroPK_Phase2, prior_samples
import torch
import numpy as np
torch.set_num_threads(1)
d=load()
q=split_and_normalize(d,d.drop(columns="MTX"))[1]
model=NeuroPK_Phase2().eval()
eps,w=prior_samples(3)
with torch.no_grad():
    c=model(create_inputs(q),eps).double()
    w=w.double()/w.double().sum()
    a=c@w
    g=(c.log()@w).exp()
    assert (a+1e-10>=g).all()
for l,h in [(-1,6),(6,15),(15,21),(21,84),(84,np.inf)]:
    k=(d.TAD>l)&(d.TAD<=h)
    print(l,h,k.sum(),np.quantile((a/g).numpy()[k],[.1,.5,.9]))
