"""v161 折内训练诊断，固定群体参数与输入。"""
import os, sys, hashlib
from pathlib import Path
import torch, pandas as pd, numpy as np
v=Path("code/v161/代码实现161")
o=Path("other/v161")
sys.path.insert(0,str(v.resolve()))
os.environ.update(MTX_PROFILE="full",MTX_ARM="N")
from model import NeuroPK_Phase2, prior_samples, prior_point
from train import decision_loss
from data_process import create_dataset_tensors,_cfg
torch.set_num_threads(1)
a=pd.read_csv(o/'预测冻结.csv',index_col="tag")
b=pd.read_csv(o/'分折.csv',index_col='fold')
print('fold,source,span_slope,raw,log,decision,roughness,all_grad,span_early,span_mid,span_late')
for fold in ['t2019','t2021','t2023']:
    src=v/f'data/full/{fold}.fit.csv'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==b.loc[fold,'full_fit']
    fit=pd.read_csv(src,float_precision='round_trip')
    n=fit.patient.nunique()
    cutoff=max(1., (n/(13+np.log(n)))**.5)
    for arm in ['D','N']:
        tag=f'full_{arm}_{fold}'
        path=v/f'model/{tag}.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==a.loc[tag,'weights']
        state=torch.load(path,map_location='cpu',weights_only=True)
        m=NeuroPK_Phase2().eval().requires_grad_(False)
        if arm=='D':
            assert 'net.span_slope' not in state['state']
            state['state']['net.span_slope']=torch.zeros(())
        m.load_state_dict(state['state'])
        slope=m.net.span_slope.requires_grad_(True)
        inp,y=create_dataset_tensors(fit,state['scaler'])
        y=y.double()
        t=inp[-1]
        z,w=prior_samples()
        c,pen=m(inp,z,regularize=True)
        p=prior_point(c,w)
        u=(p-y)/y.std(unbiased=False)
        raw=2*u.square()/((1+(u/cutoff).square()).sqrt()+1)
        width=_cfg['refine']['log_width']
        log=((p/y).log().square()+width**2).sqrt()-width
        dec=decision_loss(p,y)
        def grad(loss):
            return float(torch.autograd.grad(loss,slope,retain_graph=True)[0])
        g=[grad(q) for q in [raw.mean(),log.mean(),dec,pen]]
        total=grad((raw+log).mean()+dec+pen)
        np.testing.assert_allclose(total,sum(g),rtol=1e-5,atol=1e-6)
        local=[grad(((raw[mask]+log[mask]).mean()+decision_loss(p[mask],y[mask]))*mask.double().mean())
               for mask in [t<=6,(t>6)&(t<=15),t>15]]
        np.testing.assert_allclose(sum(local)+g[-1],total,rtol=1e-5,atol=1e-6)
        print(fold,arm,float(slope.detach()),*g,total,*local,sep=',')
