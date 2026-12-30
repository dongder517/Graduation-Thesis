"""D 冻结训练折局部导数。没有读取评价标签。"""
from pathlib import Path
import os,sys,hashlib
import numpy as np
import torch
import pandas as pd

root=Path.cwd()
v=root/'code/v158/代码实现158'
sys.path.insert(0,str(v))
os.environ.update(MTX_PROFILE="full",MTX_ARM="D")
from data_process import create_dataset_tensors
from model import NeuroPK_Phase2, prior_samples, prior_point
torch.set_num_threads(1)
man=pd.read_csv('other/v158/预测冻结.csv',index_col='tag')
files=pd.read_csv('other/v158/分折.csv',index_col='fold')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
print("train,window,n,sd_log_BSA,sd_neural_V1,CL_med,V1_med,CL_negative_pct,V1_negative_pct,CL_V1_cosine,SSE_slope_V1_BSA,SSE_slope_V1_BSA_centered,SSE_slope_V1_BW_over_BSA")
for f in ['t2019','t2021','t2023']:
    tag="full_D_"+f
    path=v/f'model/{tag}.pt'
    csv=v/f'data/full/{f}.fit.csv'
    assert digest(path)==man.loc[tag,'weights'] and digest(csv)==files.loc[f,'full_fit']
    src=pd.read_csv(csv,float_precision="round_trip")
    w=torch.load(path,map_location="cpu",weights_only=True)
    net=NeuroPK_Phase2().eval().requires_grad_(False)
    net.load_state_dict(w["state"])
    (x,c,s,ix,t),y=create_dataset_tensors(src,w["scaler"])
    loc,r=net.net(x,c,s)
    bv=torch.log(c[:,1].double()/1.97)
    bw=torch.log(torch.tensor(src.drop_duplicates('group_id').BW.to_numpy(dtype=float))/80.5)
    residual=loc[:,1]-net.net.typical(c)[:,1]
    eps,wts=prior_samples(3)
    a=(loc[:,None]+net.omega*eps).double()
    def logp(u):
        return prior_point(net.ode_solver(u,s,ix,t,r),wts,True).log()
    p=logp(a).exp()
    def derivative(j,h):
        step=torch.zeros_like(a)
        step[...,j]=h
        return (logp(a+step)-logp(a-step))/(2*h)
    cl,vol=[derivative(j,1e-4) for j in (0,1)]
    for j,z in enumerate((cl,vol)):
        torch.testing.assert_close(z,derivative(j,5e-5),rtol=2e-6,atol=2e-7)
    for name,m in [('0_6',t<=6),('6_15',(t>6)&(t<=15)),('gt15',t>15),('all',t>=0)]:
        u=cl[m]
        z=vol[m]
        def slope(b):
            return (2*(p[m]-y[m])*p[m]*z*b[ix[m]]).sum()
        values=[bv.std(),residual.std(),np.median(u),np.median(z),100*(u<0).double().mean(),100*(z<0).double().mean(),
                u@z/(u.norm()*z.norm()),slope(bv),slope(bv-bv.mean()),slope((bw-bv)-(bw-bv).mean())]
        print(f,name,int(m.sum()),*(f"{float(x):.7g}" for x in values),sep=',')
