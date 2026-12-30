"""开发表的时间与方案质量核对，限定字段，不读浓度。"""
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib

p=Path('code/v158/代码实现158/data/tran_nn.csv')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020'
plan=[a+'_'+str(i) for a in ['AMT','duration','lag'] for i in range(3)]
f=pd.read_csv(p,usecols=['TAD','group_id','year']+plan,float_precision='round_trip')
assert f.groupby('group_id')[plan].nunique().eq(1).all().all()
g=f.drop_duplicates('group_id')
a,d,l=[g[[a+'_'+str(i) for i in range(3)]].to_numpy() for a in ['AMT','duration','lag']]
assert (a>=0).all() and np.array_equal(a>0,d>0) and (l>=0).all()
span=(d+l).max(1)
print('kind,n,minute_aligned,five_min_aligned,fifteen_min_aligned,half_hour_aligned')
for k,x in [('TAD',f.TAD.to_numpy()),('span',span),('duration',d[d>0]),('lag',l[l>0])]:
    print(k,len(x),*(sum(np.abs(x*60-np.round(x*60/m)*m)<1e-6) for m in (1,5,15,30)),sep=',')
multi=a[:,1]>0
print('courses',len(g),'single',sum(~multi),'multiple',sum(multi),'three',sum(a[:,2]>0))
gap=overlap=0
for durations,lags in zip(d,l):
    seq=sorted((-t-h,-t) for h,t in zip(durations,lags) if h>0)
    assert abs(max(y for _,y in seq))<1e-9
    diffs=[x[0]-max(z[1] for z in seq[:j]) for j,x in enumerate(seq) if j]
    gap+=any(u>1e-9 for u in diffs)
    overlap+=any(u< -1e-9 for u in diffs)
print('gap',gap,'overlap',overlap,'zero_TAD',sum(f.TAD==0),'multiple_observations',sum(f.groupby('group_id').size()>1))
print('year_band,courses,percent_multi,span_median_h')
for j,k in [(0,2019),(2019,2021),(2021,2023),(2023,2025)]:
    z=(g.year>=j)&(g.year<k)
    assert sum(z)>5
    print(str(j)+'-'+str(k-1),sum(z),round(100*multi[z].mean(),4),round(np.median(span[z]),4),sep=',')
