"""在版本实现目录只用开发表和五折权重检验机制。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import pandas as pd
import torch
import data_process as dp
from model import NeuroPK_Phase2
from train import set_seed, decision_loss
from predict import WEIGHTS, predict_test
from main import splits

set_seed(42)
ratio = torch.logspace(-2,2,20,dtype=torch.double).requires_grad_()
assert torch.autograd.gradcheck(lambda x: decision_loss(x, torch.ones_like(x)), (ratio,))
f = dp.read_table("tran_nn.csv")
p = np.zeros(len(f))
states = torch.load(WEIGHTS,weights_only=True)
for (state,scaler),(_,b) in zip(states,splits(f)[:5]):
    m=NeuroPK_Phase2()
    m.load_state_dict(state)
    frame = f.iloc[b][dp.QUERY]
    p[b] = predict_test(m,frame,scaler)
    with torch.no_grad():
        x, cl, _, ix, _ = dp.create_inputs(frame,scaler)
        location,rates = m.net(x,cl)
        print('fold CL V1 V2 Q median',np.round(location.exp().median(0).values.numpy(),3),
              'speed median',np.round(rates.median(0).values.numpy(),3))
f["p"] = p
f["ratio"] = f.p/f.MTX
f["err"] = f.p-f.MTX
f["sq"] = f.err**2
f["duration"] = sum(f[f"duration_{i}"] for i in range(3))
f["amount"] = sum(f[f"AMT_{i}"] for i in range(3))
for l,h in [(-1,6),(6,15),(21,84),(84,np.inf)]:
    g=f[(f.TAD>l)&(f.TAD<=h)]
    u=g.groupby('patient').sq.sum()
    print('window',h,'top5 share',round(u.nlargest(5).sum()/u.sum(),4), 'n',len(u))
    cols=['CLCR','ALB','Age','Cr','BSA2','BUN','HCT','duration','amount','TAD']
    print('rank log ratio',g[cols].corrwith(g.ratio,method='spearman').round(3).to_dict())
    if h==15:
        for c in ['CLCR','duration','amount','TAD']:
            tab=g.groupby(pd.qcut(g[c],4,duplicates='drop'),observed=True)
            print(c,tab.agg(n=('p','size'),bias=('err','mean'),ratio=('ratio','median'),sse=('sq','sum')).round(3))
