"""Untrained covariate anchors on development patients only."""
import sys
from pathlib import Path
import torch
import numpy as np
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load, stats
from data_process import create_inputs, split_and_normalize
from model import NeuroPK_Phase2
from predict import prior_mean
torch.set_num_threads(1)
d=load()
x=split_and_normalize(d,d.drop(columns="MTX"))[1]
inputs=create_inputs(x)
net=NeuroPK_Phase2().eval()
with torch.no_grad():
    pred=prior_mean(net,inputs).numpy()
    typical=net(inputs, 0.).flatten().numpy()
for s,p in [("typical",typical),("prior",pred)]:
    for a,b in [(-1,6),(6,15),(15,21),(21,84),(84,np.inf),(-1,np.inf)]:
        mask=(d.TAD>a)&(d.TAD<=b)
        y=d.MTX[mask].to_numpy()
        print(s,a,b,mask.sum(),stats(y,p[mask]).round(5),round(np.median(p[mask]/y),4))
