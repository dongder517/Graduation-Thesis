"""仅用既有开发划分内三期训练设计，不读标签列。"""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

o=Path(__file__).resolve().parent
base=o.parents[1]
p=base/'code/v147/代码实现147/data/full'
m=pd.read_csv(o.parent/'v147/分折.csv',index_col='fold')
out=[]
for year in (2019,2021,2023):
    k=f't{year}'
    f=p/(k+'.fit.csv')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==m.loc[k,'full_fit']
    a=pd.read_csv(f,usecols=['patient','group_id','TAD','H','BW','BSA2'])
    g=a.groupby('group_id')
    b=a.drop_duplicates('group_id').copy()
    rep=b.patient.value_counts()
    obs=g.size()
    multi=b.patient.isin(rep[rep>1].index)
    groups=a.groupby('patient').size()
    t=a.TAD
    wt=1/(groups[a.patient].to_numpy()*len(groups))
    assert np.allclose(pd.Series(wt).groupby(a.patient).sum(),1/len(groups))
    u=(.007184*b.H**.725*b.BW**.425/1.73)**.23
    out.append(dict(year=year,patients=len(rep),repeat_patients=(rep>1).sum(),
                    courses=len(b),repeated_courses=multi.sum(),multiple=(obs>1).sum(),
                    single=(obs==1).sum(),joint=len(set(a.loc[t<=6,'group_id'])&set(a.loc[(t>6)&(t<=15),'group_id'])),
                    BSA_multiplier_p05=u.quantile(.05),BSA_multiplier_p95=u.quantile(.95),
                    n=len(t),first=(t<=6).sum(),second=((t>6)&(t<=15)).sum(),
                    late=(t>15).sum(),very_late=(t>84).sum(),
                    obs_patient_max=groups.max(),patient_ess=1/(wt@wt),
                    weighted_early=wt[t<=15].sum(),nominal_early=(t<=15).mean()))
r=pd.DataFrame(out)
print(r.round(5).to_string(index=False))
r.to_csv(o/'训练设计.csv',index=False,mode='x')
