"""模拟数据的完整训练恢复。无真实浓度列或持出查询。"""
from pathlib import Path
import os,sys,hashlib
import numpy as np
import pandas as pd
import torch
o=Path(__file__).resolve().parent
v=o.parents[1]/'code/v148/代码实现148'
os.environ.update(MTX_ARM='X',MTX_PROFILE='full')
sys.path.insert(0,str(v))
import train,model,data_process as dp
from predict import prior_mean
from data_process import create_inputs,fit_scaler,QUERY
def load(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
a=pd.read_csv(o/'分折.csv',index_col='fold').loc['t2019']
src=v/'data/full/t2019.fit.csv'
load(src,a.full_fit)
x=pd.read_csv(src,usecols=['patient',*QUERY],float_precision='round_trip')
assert 'MTX' not in x and x.patient.nunique()==168 and len(x)==1518
tag='full_X_t2019'
path=v/'model'/(tag+'.pt')
load(path,pd.read_csv(o/'reference.csv',index_col='tag').loc[tag,'weights'])
saved=torch.load(path,weights_only=True,map_location='cpu')
assert saved['task']==tag
scaler=fit_scaler(x)
np.testing.assert_array_equal(scaler,saved['scaler'])
inp=create_inputs(x[QUERY],scaler)
patient=torch.tensor(pd.factorize(x.drop_duplicates('group_id').patient)[0])
teacher=model.NeuroPK_Phase2()
teacher.load_state_dict(saved['state'])
teacher.eval().requires_grad_(False)
true,r=teacher.net(*inp[:3])
point=prior_mean(teacher,inp).log()
cfg=dp._cfg['model']
rows=[]
for sim in [14801,14802,14803]:
    train.set_seed(sim)
    u=torch.randn(168,1,4)
    w=torch.randn(len(patient),1,1)
    z=train.combine_effects(u,w,patient)
    wide=torch.rand(len(x))<cfg["wide_probability"]
    sd=teacher.log_noise.exp()*torch.where(wide,cfg['wide_ratio'],1.)
    y=teacher(inp,z)[:,0]*torch.exp(sd*torch.randn(len(x)))
    assert (y>0).all() and y.isfinite().all()
    for seed in [42,47]:
        for arm in ['X','N']:
            rec=dict(sim=sim,seed=seed,arm=arm,failure='')
            try:
                train.ARM=model.ARM=dp.ARM=arm
                train.set_seed(seed)
                m=train.fit_base(x.assign(MTX=y.numpy()),scaler)
                m.eval().requires_grad_(False)
                loc,s=m.net(*inp[:3])
                for j,k in enumerate(['CL','V1','V2','Q']):
                    d=(loc-true)[:,j].double()
                    rec[k+'_bias']=d.mean().item()
                    rec[k+'_rmse']=d.square().mean().sqrt().item()
                rec['speed_rmse']=(s[:,1:].log()-r[:,1:].log()).square().mean().sqrt().item()
                rec['point_rmse']=(prior_mean(m,inp).log()-point).square().mean().sqrt().item()
                assert np.isfinite(rec['point_rmse'])
            except (RuntimeError,FloatingPointError,AssertionError,ValueError) as e:
                rec['failure']=type(e).__name__
            rows.append(rec)
            print(sim,seed,arm,rec.get('point_rmse'),rec['failure'],flush=True)
pd.DataFrame(rows).to_csv(o/'模拟恢复.csv',index=False,mode='x')
