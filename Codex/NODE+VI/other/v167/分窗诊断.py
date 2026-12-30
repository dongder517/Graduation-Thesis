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
print("train,window,mean_score,sd_score,dSSE,leave_min,leave_max,drefine,dMAPE")
from train import decision_loss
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
    typ=net.net.typical(c)
    # Using typical two-compartment infusion only, before any neural modification.
    t0=torch.zeros(len(c),dtype=torch.double)
    ids=torch.arange(len(c))
    end=net.ode_solver(typ[:,None],s,ids,t0,torch.ones_like(r))[:,0]
    retained=end*typ[:,1].double().exp()/s[:,:,0].double().sum(1)
    assert ((retained>0)&(retained<1)).all()
    l=(-retained.log()).log()
    h=(l-l.mean())/l.std(unbiased=False)
    n=src.patient.nunique()
    cutoff=max(1., (n/(13+np.log(n)))**.5)
    y=y.double()
    k=(typ[:,0]-typ[:,1]).double()
    first=(k-k.mean())/k.std(unbiased=False)
    for order in [3,None]:
        eps,wt=prior_samples(order)
        a=loc[:,None]+net.omega*eps
        theta=torch.zeros_like(t,requires_grad=True)
        def pulse(u,b):
            return torch.sin(np.pi*((t-u)/(b-u)).clamp(0.,1.)).square()*((b-u)/np.pi)*((t>u)&(t<b))
        st=t+pulse(6,15)*torch.tanh(theta*h[ix])-pulse(0,6)*torch.tanh(theta*first[ix])
        p=prior_point(net.ode_solver(a,s,ix,st,r),wt,order==3)
        u=(p-y)/y.std(unbiased=False)
        robust=2*u.square()/((1+(u/cutoff).square()).sqrt()+1)+((p/y).log().square()+.25).sqrt()-.5
        def grad(x):
            return torch.autograd.grad(x,theta,retain_graph=True)[0]
        if order==3:
            se=grad((p-y).square().sum())
            ape=grad(100*(p/y-1).abs().mean())
        else:
            g=grad(robust.mean()+decision_loss(p,y))
    for name,m in [('0_6',t<=6),('6_15',(t>6)&(t<=15)),('gt15',t>15),('all',t>=0)]:
        vals=pd.Series(se[m].numpy(),index=src.patient.to_numpy()[m.numpy()]).groupby(level=0).sum()
        leave=vals.sum()-vals
        print(f,name,*(f"{float(x):.7g}" for x in [l.mean(),l.std(unbiased=False),vals.sum(),leave.min(),leave.max(),g[m].sum(),ape[m].sum()]),sep=',')
