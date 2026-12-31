"""只读取 v165 的三个向前训练折及其权重，核对次窗局部梯度和体型共线。"""
import os,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
v=Path("code/v165/代码实现165")
o=Path("other/v165")
os.environ.update(MTX_ARM="N",MTX_PROFILE="full")
sys.path.insert(0,str(v.resolve()))
from data_process import create_dataset_tensors
from model import NeuroPK_Phase2,prior_point,prior_samples
torch.set_num_threads(1)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def folds():
    plan=pd.read_csv(o/'分折.csv',index_col='fold')
    old=pd.read_csv(o/'预测冻结.csv',index_col='tag')
    for f in ['t2019','t2021','t2023']:
        tag='full_N_'+f
        path=v/f'data/full/{f}.fit.csv'
        model=v/f'model/{tag}.pt'
        assert digest(path)==plan.loc[f,'full_fit'] and digest(model)==old.loc[tag,'weights']
        frame=pd.read_csv(path,float_precision="round_trip")
        weights=torch.load(model,map_location='cpu',weights_only=True)
        assert weights['task']==tag
        m=NeuroPK_Phase2().eval().requires_grad_(False)
        m.load_state_dict(weights['state'],strict=True)
        inputs,y=create_dataset_tensors(frame,weights['scaler'])
        yield f,frame,m,inputs,y.double()
if __name__=="__main__":
    z,w=prior_samples(3)
    rows=[]
    for f,frame,m,inputs,y in folds():
        x,c,s,j,t=inputs
        loc,r=m.net(x,c,s)
        amt,dur,lag=s.double().unbind(-1)
        span=(dur+lag).amax(1)
        a=(2*(amt*(lag+dur*.5)).sum(1)/amt.sum(1)/span-1).abs()
        multi=amt[:,1]>0
        a=torch.where(a>1e-7,a,0.)
        scale=a[a>0].square().mean().sqrt()
        phase=((t-6)/9).clamp(0,1)
        pulse=9/torch.pi*(phase*torch.pi).sin().square()*((t>6)&(t<15))
        vtime=t.clone().requires_grad_(True)
        point=prior_point(m((x,c,s,j,vtime),z),w,True)
        slope=torch.autograd.grad(point.sum(),vtime)[0]
        assert (slope<0).all()
        p=point.detach()
        for key,h in [('magnitude',a/scale),('protocol',multi.double()),('population',torch.ones_like(a))]:
            dp=-.9*slope*pulse*h[j]
            mask=(t>6)&(t<15)&(h[j]!=0)
            sub=frame[mask.numpy()]
            e=(p-y)
            out=dict(fold=f,direction=key,n=len(sub),keys=sub.patient.nunique(),scale=float(scale))
            if out['keys']>=5:
                grad=2*dp*e
                by=pd.Series(grad.numpy()).groupby(frame.patient).sum()
                out.update(bias=e[mask].mean().item(),sse_slope=grad.sum().item(),
                    min_delete=float(by.sum()-by.max()),max_delete=float(by.sum()-by.min()),
                    mape_slope=100*(dp*e.sign()/y).mean().item())
            rows.append(out)
    pd.DataFrame(rows).to_csv(sys.stdout,index=False,float_format="%.6g")
