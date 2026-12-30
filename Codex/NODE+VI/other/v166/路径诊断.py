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
print("train,window,path,n,sd_path,neural_sd,correlation_path_neural,SSE_slope,drop_min,drop_max,abs_pct_slope")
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
    cr=-.49*torch.log(c[:,3].double()/(88.4*.74))
    typ=net.net.typical(c)
    clear=(typ[:,0]-net.net.baseline[0]).double()
    ft=(loc-typ).double()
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
        for name0,val,jac,k in [('size',bv,vol,1),('creatinine',cr,cl,0),('clinical_CL',clear,cl,0),('k10',clear-bv,(cl-vol)/2,2)]:
            resid=ft[:,k] if k<2 else ft[:,0]-ft[:,1]
            centered=val-val.mean()
            corr=np.corrcoef(centered,resid)[0,1]
            slope=p[m]*jac[m]*centered[ix[m]]
            e=p[m]-y[m]
            rows=pd.Series((2*e*slope).numpy(),index=src.patient.to_numpy()[m.numpy()])
            g=rows.groupby(level=0).sum()
            leave=g.sum()-g
            vals=[val.std(),resid.std(),corr,g.sum(),leave.min(),leave.max(),(100*e.sign()*slope/y[m]).mean()]
            print(f,name,name0,int(m.sum()),*(f"{float(x):.8g}" for x in vals),sep=',')
