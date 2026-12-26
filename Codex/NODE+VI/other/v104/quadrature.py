"""用所有开发折外样本检查先验积分节点数对预测的影响。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from data_process import QUERY, create_inputs, read_table
from predict import WEIGHTS
from model import NeuroPK_Phase2, prior_samples
from train import set_seed
from main import splits

set_seed(42)
f = read_table("tran_nn.csv")
states = torch.load(WEIGHTS, weights_only=True)
pred = []
with torch.no_grad():
    for state, (_,b) in zip(states,splits(f)):
        weights,scaler = state
        model = NeuroPK_Phase2().eval()
        model.load_state_dict(weights)
        inputs = create_inputs(f.iloc[b][QUERY],scaler)
        cols = []
        for order in (None,3,5):
            eps,w = prior_samples(order)
            w = w.double()
            values = model(inputs,eps).log()
            cols.append((values@(w/w.sum())).exp().numpy())
        pred.append(np.stack(cols,axis=1))
p = np.vstack(pred)
for j in [0,1]:
    print("prior",j,np.quantile(np.abs(p[:,j]/p[:,2]-1),[.5,.95,.99,1]))
