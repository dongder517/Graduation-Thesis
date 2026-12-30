"""比较群体精修两种训练损失的标量导数，只处理同折 D 的训练数据。"""
from pathlib import Path
import hashlib,os,sys
import numpy as np
import pandas as pd
import torch
o=Path(__file__).resolve().parent
v=o.parents[1]/'code/v151/代码实现151'
os.environ.update(MTX_ARM='D',MTX_PROFILE='full')
sys.path.insert(0,str(v))
from model import NeuroPK_Phase2,prior_samples,prior_point
from data_process import create_dataset_tensors,fit_scaler
def check(src,key):
    assert hashlib.sha256(src.read_bytes()).hexdigest()==key
p=pd.read_csv(o/'分折.csv',index_col='fold')
ref=pd.read_csv(o/'reference.csv',index_col='tag')
rows=[]
for yr in (2019,2021,2023):
    k=f't{yr}'
    path=v/'data/full'/(k+'.fit.csv')
    check(path,p.loc[k,'full_fit'])
    x=pd.read_csv(path,float_precision='round_trip')
    tag='full_D_'+k
    src=v/'model'/(tag+'.pt')
    check(src,ref.loc[tag,'weights'])
    w=torch.load(src,weights_only=True,map_location='cpu')
    assert w['task']==tag
    np.testing.assert_array_equal(fit_scaler(x),w['scaler'])
    m=NeuroPK_Phase2()
    m.load_state_dict(w['state'],strict=True)
    m.eval().requires_grad_(False)
    I,y=create_dataset_tensors(x,w['scaler'])
    eps,wt=prior_samples()
    point=prior_point(m(I,eps),wt)
    err=(point-y.double())/y.double().std(unbiased=False)
    n=x.patient.nunique()
    c=max(1.,(n/(13+np.log(n)))**.5)
    u=err.detach().requires_grad_(True)
    d=2*u.square()/((1+(u/c).square()).sqrt()+1)
    g=torch.autograd.grad(d.sum(),u)[0]
    torch.testing.assert_close(g,2*u/(1+(u/c).square()).sqrt())
    for trial,z in [('robust',g),('square',2*err)]:
        values=z.abs().numpy()
        mass=values.sum()
        by_patient=pd.Series(values).groupby(x.patient).sum()
        early=x.TAD<=15
        rows.append(dict(year=yr,criterion=trial,N=len(x),patients=n,c=c,
             over_count=int((err.abs()>c).sum()),max_abs_u=err.abs().max().item(),
             total=mass,patient_peak=by_patient.max()/mass,
             top5=by_patient.nlargest(5).sum()/mass,
             early_share=values[early].sum()/mass,first_share=values[x.TAD<=6].sum()/mass))
r=pd.DataFrame(rows)
print(r.round(5).to_string(index=False))
r.to_csv(o/'精修导数.csv',index=False,mode='x')
