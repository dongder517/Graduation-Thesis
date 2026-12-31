"""只在 v165 时间训练折内评估分期支持和风险。观测年份仅做分组，不进预测器。"""
import sys
from pathlib import Path
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path('other/v168').resolve()))
from 训练方向 import folds,prior_samples,prior_point,digest,v
from train import protocol_weights,decision_loss,_cfg
tab=v/'data/tran_nn.csv'
assert digest(tab)=='2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020'
meta=pd.read_csv(tab,usecols=['group_id','TAD','year','patient'],float_precision='round_trip').set_index(['group_id','TAD'])
assert meta.index.is_unique
rows=[]
for f,train,m,inputs,y in folds():
    x,c,s,j,t=inputs
    r=meta.loc[pd.MultiIndex.from_frame(train[['group_id','TAD']])]
    assert r.year.max()<int(f[1:]) and np.array_equal(train.patient,r.patient)
    years=r.year.to_numpy()
    split=min(np.unique(years)[:-1],key=lambda u:abs(2*(years<=u).sum()-len(years)))
    recent=torch.tensor(years>split)
    balance=protocol_weights(s,j)
    z,w=prior_samples()
    p=prior_point(m(inputs,z),w)
    n=train.patient.nunique()
    cut=max(1.,(n/(13+np.log(n)))**.5)
    u=(p-y)/y.std(unbiased=False)
    width=_cfg['refine']['log_width']
    q=2*u.square()/((1+(u/cut).square()).sqrt()+1)+((p/y).log().square()+width**2).sqrt()-width
    losses=[]
    for group in [~recent,recent]:
        wgt=balance[group]/balance[group].sum()
        losses.append(float(wgt@q[group]+decision_loss(p[group],y[group],wgt)))
    mass=torch.stack([balance[~recent].sum(),balance[recent].sum()])
    adj=torch.softmax(mass.log()+torch.tensor(losses,dtype=torch.double),0)
    for k,g in enumerate([~recent,recent]):
        keys=train.loc[g.numpy(),'patient']
        assert keys.nunique()>=5
        rows.append(dict(fold=f,boundary=split,recent=k,n=int(g.sum()),patients=keys.nunique(),
            early=int((g&(t<=6)).sum()),middle=int((g&(t>6)&(t<=15)).sum()),
            multiple=float((s[j[g],1,0]>0).double().mean()),mass=mass[k].item(),
            risk=losses[k],tilted_mass=adj[k].item()))
pd.DataFrame(rows).to_csv(sys.stdout,index=False,float_format="%.7g")
