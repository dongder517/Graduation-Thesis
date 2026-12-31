"""条件目标剖面。固定 v165 的编码器和头权重，在各给定总斜率下重新拟合 13 个偏置。"""
from pathlib import Path
import sys
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path('other/v168').resolve()))
from 训练方向 import folds,prior_point,prior_samples
from train import aggregate,protocol_weights,decision_loss,_cfg
from copy import deepcopy
torch.set_num_threads(1)
rows=[]
cfg=_cfg['refine']
for fold,frame,old,inputs,y in folds():
    x,c,s,j,t=inputs
    b=(c[:,1].double()/1.97).log()
    b=b-b.mean()
    init=old.net(x,c,s)[0][:,1].double()
    slope=(b@init)/(b@b)
    weights=protocol_weights(s,j)
    n=frame.patient.nunique()
    cutoff=max(1.,(n/(13+np.log(n)))**.5)
    scale=y.std(unbiased=False)
    z,w=prior_samples()
    for gamma in [0.,.25,.5,.75,1.,1.25]:
        m=deepcopy(old)
        bias=[m.net.head.bias,m.net.velocity.bias]
        anc=[a.detach().clone() for a in bias]
        for a in bias:a.requires_grad_(True)
        delta=(gamma-slope)*b
        opt=torch.optim.LBFGS(bias,max_iter=cfg["steps"],line_search_fn="strong_wolfe")
        stats={}
        def closure():
            opt.zero_grad()
            loc,r=m.net(x,c,s)
            par=(loc[:,None]+m.omega*z).double()
            par[:,:,1]=par[:,:,1]+delta[:,None]
            pred=prior_point(m.ode_solver(par,s,j,t,r),w)
            d=(pred/y).log()
            u=(pred-y)/scale
            q=2*u.square()/((1+(u/cutoff).square()).sqrt()+1)
            q=q+(d.square()+cfg['log_width']**2).sqrt()-cfg['log_width']
            risk=aggregate(q,weights)+decision_loss(pred,y,weights)
            ridge=.5*cfg['ridge']*sum((a-b0).square().sum() for a,b0 in zip(bias,anc))
            rough=_cfg['model']['roughness_hours']*(r.double().diff(dim=1).square()/m.ode_solver.knots.diff()).sum(1).mean()
            total=risk+ridge+rough
            total.backward()
            err=(pred.detach()-y)**2
            stats.update(objective=total.item(),risk=risk.item(),ridge=ridge.item(),rough=rough.item(),
                         gmax=max(p.grad.abs().max().item() for p in bias),SSE=err.sum().item(),
                         early=err[t<=6].sum().item(),mid=err[(t>6)&(t<=15)].sum().item())
            return total
        start=opt.step(closure).item()
        assert closure().item()<=start+1e-7
        rows.append(dict(fold=fold,gamma=gamma,start=start,**stats))
pd.DataFrame(rows).to_csv(sys.stdout,index=False,float_format='%.10g')
