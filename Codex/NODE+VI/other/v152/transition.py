"""隔离重演一对 D/N 的精修前网络，复核每个正式任务的不动参数。"""
import os,sys,hashlib
from pathlib import Path
import torch
import pandas as pd
import numpy as np
o=Path(__file__).resolve().parent
v=o.parents[1]/"code/v152/代码实现152"
sys.path.insert(0,str(v))
os.environ.update(MTX_ARM='D',MTX_PROFILE='full')
import model,train,data_process as dp
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=o/'预测冻结.csv'
assert digest(manifest)==(o/'runtime/frozen.sha256').read_text().split()[0]
locked=pd.read_csv(manifest,index_col='tag')
plan=pd.read_csv(o/'分折.csv',index_col='fold')
def load(name):
    f=v/'model'/(name+'.pt')
    assert digest(f)==locked.loc[name,'weights']
    w=torch.load(f,map_location='cpu',weights_only=True)
    assert w['task']==name
    return w['state']
def equal(s,t):
    assert s.keys()==t.keys()
    return all(torch.equal(s[k],t[k]) for k in s)
allowed={'net.head.bias','net.velocity.bias'}
assert len(plan)==18
rows=[]
for profile in ['full','reduced']:
    for tag in plan.index:
        D,N=[load(f'{profile}_{arm}_{tag}') for arm in ['D','N']]
        assert D.keys()==N.keys()
        assert sum(D[k].numel() for k in allowed)==13
        differences={k for k in D if not torch.equal(D[k],N[k])}
        assert not differences-allowed
        rows.append(dict(profile=profile,fold=tag,n_unchanged=sum(D[k].numel() for k in D if k not in allowed),
                         n_changed=sum(int((D[k]!=N[k]).sum()) for k in allowed)))
# 预定仅对最早向前训练期完整输入做两次独立重演。
fold='t2019'
file=v/'data/full'/(fold+'.fit.csv')
assert digest(file)==plan.loc[fold,'full_fit']
f=pd.read_csv(file,float_precision="round_trip")
assert list(f)==["patient"]+dp.QUERY+["MTX"]
inputs=dp.create_dataset_tensors(f,dp.fit_scaler(f))
group=f.drop_duplicates("group_id").patient
patient_index=torch.tensor(pd.factorize(group)[0])
snapshots={}
for arm in ['D','N']:
    name=f'full_{arm}_{fold}'
    model.ARM=train.ARM=dp.ARM=arm
    train.set_seed(int(locked.loc[name,'seed']))
    m=train.train_phase1(inputs)
    assert m.init_digest==locked.loc[name,'initial']
    m=train.train_phase2(m,inputs,patient_index)
    snapshots[arm]={k:t.clone() for k,t in m.state_dict().items()}
    m=train.refine_population(m,inputs,group.nunique())
    assert equal(m.state_dict(),load(name))
assert equal(snapshots['D'],snapshots['N'])
print("full t2019: identical before refinement. Both replays exactly match frozen weights.")
a=pd.DataFrame(rows)
print(a.groupby("profile").agg({"n_changed":["min","max"],"n_unchanged":"min"}))
a.to_csv(o/'精修权重核验.csv',index=False,mode='x')
