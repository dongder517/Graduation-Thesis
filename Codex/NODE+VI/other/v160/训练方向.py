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
print("train,window,n,metric,common_relative_norm,lead_fraction,ratio_alignment,sd_common_ft,sd_difference_ft")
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
    ft=loc-net.net.typical(c)-net.net.head.bias
    std_c=(ft[:,0]+ft[:,1]).std()/2**.5
    std_d=(ft[:,0]-ft[:,1]).std()/2**.5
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
        for label,scale in [("log",torch.ones_like(u)),("raw",p[m])]:
            j=np.stack((u*scale,z*scale),axis=1)
            _,sv,right=np.linalg.svd(j,full_matrices=False)
            diff=np.array([1.,-1.])/np.sqrt(2)
            common=np.array([1.,1.])/np.sqrt(2)
            ratio=np.linalg.norm(j@common)/np.linalg.norm(j@diff)
            frac=sv[0]**2/(sv@sv)
            cosine=abs(right[0]@diff)
            print(f,name,int(m.sum()),label,*(f"{float(v):.7g}" for v in [ratio,frac,cosine,std_c,std_d]),sep=",")
