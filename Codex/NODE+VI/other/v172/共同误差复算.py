"""评分后误差方向和区间距离。全体开发预测均在此分析前冻结，不生成新预测。"""
from pathlib import Path
import sys
import pandas as pd,numpy as np
sys.path.insert(0,str(Path("other/v168").resolve()))
from 误差诊断 import load
versions=[165,168,169,170,171,172]
ref=load(165).drop(columns='p')
cols=[]
for i in versions:
    d=load(i)
    pd.testing.assert_frame_equal(d.drop(columns='p'),ref,check_exact=True)
    cols.append(d.p.to_numpy())
p=np.stack(cols,1)
y=ref.MTX.to_numpy()
r=(p-y[:,None])
under=np.maximum(0,-r.max(1))
over=np.maximum(0,r.min(1))
win=(ref.TAD>6)&(ref.TAD<=15)
parts=[('all',ref.TAD>=0),('0_6',ref.TAD<=6),('6_15',win),('gt15',ref.TAD>15),
       ('6_15_single',win&~ref.multi),('6_15_multiple',win&ref.multi)]
rows=[]
for name,mask in parts:
    a=under[mask]
    b=over[mask]
    k=ref[mask].patient.nunique()
    assert k>=5
    all_lower=(a>0)
    stat=dict(region=name,n=len(a),keys=k,all_under=int(all_lower.sum()),all_over=int((b>0).sum()),
        mixed=int(((a==0)&(b==0)).sum()),under_min_sse=a@a,over_min_sse=b@b,
        total_min_sse=a@a+b@b,under_keys=ref[mask].loc[all_lower,'patient'].nunique())
    if name=='all':
        sst=((y-y.mean())**2).sum()
        stat.update(sst=sst,upper=1-(a@a+b@b)/sst,budget=.2*sst,min_corr=np.corrcoef(r.T)[np.triu_indices(len(versions),1)].min())
    rows.append(stat)
pd.DataFrame(rows).to_csv(sys.stdout,index=False,float_format='%.12g')
