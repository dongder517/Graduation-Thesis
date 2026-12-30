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
print("train,window,patients,n,multi_percent,center_sd,logspan_sd,sd_clock_shift,sd_change_percent,max_change_percent,SSE_deriv_center,SSE_deriv_logspan,drop_one_key_min,drop_one_key_max,robust_deriv_logspan")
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
    amt,dur,lag=s.unbind(-1)
    span=(dur+lag).amax(1)
    ctr=2*(amt*(lag+dur/2)).sum(1)/amt.sum(1)/span-1
    h=(span/3.).log()
    ft=net.net.static_encoder(x,c[:,-1].long()-1)
    def rates(a,b):
        gate=net.net.gate(torch.stack([a,b],1))
        v=net.net.velocity(ft*(2*gate.sigmoid())).tanh().exp()
        return torch.cat((torch.ones_like(v[:,:1]),v),1)
    torch.testing.assert_close(rates(h,ctr),r)
    empty=rates(h*0,ctr*0)
    eps,wts=prior_samples(3)
    a=loc[:,None]+net.omega*eps
    def predict(b):
        return prior_point(net.ode_solver(a,s,ix,t,b),wts,True)
    pred=predict(r)
    diff=(pred/predict(empty)-1)*100
    qp=net.net.velocity(ft*(2*net.net.gate(torch.stack([h,ctr],1)).sigmoid()))
    def gradient(feature):
        z=torch.zeros(len(t),dtype=torch.double,requires_grad=True)
        v=(qp[ix].double()+feature[ix].double()[:,None]*z[:,None]).tanh().exp()
        # 每行独立积分以取导数。固定本折群体参数，不再优化。
        all_rates=torch.cat((torch.ones_like(v[:,:1]),v),1)
        tau=net.ode_solver.clock(all_rates,torch.arange(len(t)),t)
        out=prior_point(net.ode_solver(a,s,ix,tau,torch.ones_like(r)),wts,True)
        torch.testing.assert_close(out,pred,atol=2e-6,rtol=2e-6)
        e=out[m]-y[m]
        u=e/y.double().std(unbiased=False)
        robust=2*((1+u*u).sqrt()-1)
        r_grad=torch.autograd.grad(robust.sum(),z,retain_graph=True)[0].sum()
        grad=torch.autograd.grad(e.square().sum(),z)[0]
        grouped=pd.Series(grad.numpy()).groupby(src.patient).sum()
        total=grouped.sum()
        return total,total-grouped.max(),total-grouped.min(),r_grad
    for name,m in [('0_6',t<=6),('6_15',(t>6)&(t<=15)),('gt15',t>15),('all',t>=0)]:
        j=ix[m]
        values=[100*(amt[j,1]>0).double().mean(),ctr[j].std(),h[j].std(),(r[j,1:]-empty[j,1:]).std(),
                diff[m].std(),diff[m].abs().max(),gradient(ctr)[0],*gradient(h)]
        n=src.loc[m.numpy(),'patient'].nunique()
        assert n>=5
        print(f,name,n,len(j),*(f"{float(b):.7g}" for b in values),sep=',')
