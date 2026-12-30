"""评分后仅用查询输入及冻结权重。比较同一检查点移除单条通路后的预测变化。"""
import hashlib,os,sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch

i=int(sys.argv[1])
assert i in (161,162)
o=Path(f'other/v{i}')
v=Path(f'code/v{i}/代码实现{i}')
os.environ.update(MTX_PROFILE='full',MTX_ARM='N')
sys.path.insert(0,str(v.resolve()))
from model import NeuroPK_Phase2
from predict import prior_mean
from data_process import create_inputs
torch.set_num_threads(1)
def check(p,d):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==d
a=pd.read_csv(o/'预测冻结.csv',index_col='tag')
b=pd.read_csv(o/'分折.csv',index_col='fold')
print('year,coefficient,n,mean_abs_change,relative_abs_pct,max_abs_change,drift_RMS')
for fold in ('t2019','t2021','t2023'):
    tag='full_N_'+fold
    d=a.loc[tag]
    path=v/f'model/{tag}.pt'
    pred=v/f'data/pred/{tag}.npy'
    src=v/f'data/full/{fold}.query.csv'
    check(path,d.weights)
    check(pred,d.prediction)
    check(src,b.loc[fold,'full_query'])
    q=pd.read_csv(src,float_precision="round_trip")
    assert not {'MTX','patient','year'} & set(q)
    w=torch.load(path,map_location='cpu',weights_only=True)
    m=NeuroPK_Phase2().eval().requires_grad_(False)
    m.load_state_dict(w['state'])
    inputs=create_inputs(q,w['scaler'])
    p=prior_mean(m,inputs).numpy()
    np.testing.assert_allclose(p,np.load(pred,allow_pickle=False)[:,0],rtol=1e-12)
    coeff=m.net.span_slope.item()
    m.net.span_slope.zero_()
    h=prior_mean(m,inputs).numpy()
    diff=p-h
    print(fold,coeff,len(p),np.mean(abs(diff)),100*np.mean(abs(diff/h)),abs(diff).max(),np.sqrt(np.mean(diff**2)),sep=',')
