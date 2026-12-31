"""只读取 v170 的三个向前训练折及其权重，复算训练分期风险。"""
import os,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
v=Path("code/v170/代码实现170")
o=Path("other/v170")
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
from train import protocol_weights,decision_loss,_cfg
tab=v/'data/tran_nn.csv'
assert digest(tab)=='2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020'
meta=pd.read_csv(tab,usecols=['group_id','TAD','year','patient'],float_precision='round_trip').set_index(['group_id','TAD'])
assert meta.index.is_unique
rows=[]
for f,train,m,inputs,y in folds():
    x,c,s,j,t=inputs
    r=meta.loc[pd.MultiIndex.from_frame(train[['group_id','TAD']])]
    assert r.year.max()<int(f[1:]) and np.array_equal(train.patient,r.patient)
    years=r.year.to_numpy()
    split=min(np.unique(years)[:-1],key=lambda u:abs(2*(years<=u).sum()-len(years)))
    recent=torch.tensor(years>split)
    balance=protocol_weights(s,j)
    z,w=prior_samples()
    p=prior_point(m(inputs,z),w)
    n=train.patient.nunique()
    cut=max(1.,(n/(13+np.log(n)))**.5)
    u=(p-y)/y.std(unbiased=False)
    width=_cfg['refine']['log_width']
    q=2*u.square()/((1+(u/cut).square()).sqrt()+1)+((p/y).log().square()+width**2).sqrt()-width
    losses=[]
    for group in [~recent,recent]:
        wgt=balance[group]/balance[group].sum()
        losses.append(float(wgt@q[group]+decision_loss(p[group],y[group],wgt)))
    mass=torch.stack([balance[~recent].sum(),balance[recent].sum()])
    adj=torch.softmax(mass.log()+torch.tensor(losses,dtype=torch.double),0)
    for k,g in enumerate([~recent,recent]):
        keys=train.loc[g.numpy(),'patient']
        assert keys.nunique()>=5
        rows.append(dict(fold=f,boundary=split,recent=k,n=int(g.sum()),patients=keys.nunique(),
            early=int((g&(t<=6)).sum()),middle=int((g&(t>6)&(t<=15)).sum()),
            multiple=float((s[j[g],1,0]>0).double().mean()),mass=mass[k].item(),
            risk=losses[k],tilted_mass=adj[k].item()))
pd.DataFrame(rows).to_csv(sys.stdout,index=False,float_format="%.7g")
