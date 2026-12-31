"""固定 v165 训练折编码器，检验中央室结构幂可以被线性头代偿的程度。无持出数据。"""
from pathlib import Path
import sys
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path('other/v168').resolve()))
from 训练方向 import folds,prior_point,prior_samples
z,w=prior_samples(3)
rows=[]
for f,frame,m,(x,c,s,j,t),y in folds():
    loc,r=m.net(x,c,s)
    H=m.net.static_encoder(x,c[:,-1].long()-1).double()
    H=torch.cat([torch.ones((len(H),1),dtype=H.dtype),H],dim=1)
    b=(c[:,1].double()/1.97).log()
    a=H.numpy()
    coef,_,rank,_=np.linalg.lstsq(a,b.numpy(),rcond=None)
    projection=H@torch.tensor(coef)
    remainder=b-projection
    np.testing.assert_allclose(H.T@remainder,0.,atol=1e-9)
    var=b-b.mean()
    frac=1-(remainder@remainder)/(var@var)
    neural=loc[:,1].double()-m.net.typical(c)[:,1].double()
    slope=(neural@var)/(var@var)
    par=(loc[:,None]+m.omega*z).double()
    base=prior_point(m.ode_solver(par,s,j,t,r),w,True)
    for gamma in [0.,.25,.50,.75,1.]:
        raw=(gamma-1)*b
        adjusted=(gamma-1)*remainder
        alt=par.clone()
        alt[:,:,1]+=adjusted[:,None]
        p=prior_point(m.ode_solver(alt,s,j,t,r),w,True)
        delta=(p-base).square().sum()
        obs=(base-y).square().sum()
        upper=1-(max(0,float(obs.sqrt()-delta.sqrt()))**2)/float(((y-y.mean())**2).sum())
        rec=dict(fold=f,rank=rank,courses=len(b),exponent=gamma,head_slope=slope.item(),total_slope=1+slope.item(),
                 linear_R2=frac.item(),rmse_before=raw.square().mean().sqrt().item(),rmse_after=adjusted.square().mean().sqrt().item(),
                 mean_abs_pct=100*(p/base-1).abs().mean().item(),head_change_norm=np.linalg.norm((1-gamma)*coef[1:]),
                 forward_train_SSE=(p-y).square().sum().item(),training_R2_bound=upper)
        rows.append(rec)
pd.DataFrame(rows).to_csv(sys.stdout,index=False,float_format='%.8g')
