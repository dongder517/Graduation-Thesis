"""训练折内给药构成与候选权重的集中程度。无持出、无浓度。"""
from pathlib import Path
import numpy as np,pandas as pd,hashlib
fs=pd.read_csv('other/v158/分折.csv',index_col='fold')
print('fold,n,patients,percent_multi,percent_multi_sqrt,ess_fraction_sqrt,ess_fraction_equal,max_pid_share_sqrt,max_pid_share_equal,multi_keys,nonuniform_percent_in_multi')
for fold in fs.index:
    p=Path(f'code/v158/代码实现158/data/full/{fold}.fit.csv')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==fs.loc[fold,'full_fit']
    x=pd.read_csv(p,usecols=lambda c:c.startswith(('AMT','duration','lag')) or c=='patient',float_precision='round_trip')
    a,d,l=[x[[k+'_'+str(i) for i in range(3)]].to_numpy() for k in ['AMT','duration','lag']]
    centroid=((l+d*.5)*a).sum(1)/a.sum(1)
    asym=2*centroid/(l+d).max(1)-1
    m=a[:,1]>0
    assert m.sum()>0 and (~m).sum()>0
    multikeys=x.loc[m,'patient'].nunique()
    assert multikeys>=5
    freq=np.where(m,m.mean(),1-m.mean())
    def norm(t):
        d=freq**(-t)
        return d/d.sum()
    def diag(z):
        return (1/(len(z)*(z@z)),100*pd.Series(z).groupby(x.patient).sum().max())
    w=norm(.5)
    b=norm(1.)
    s,ps=diag(w)
    e,pe=diag(b)
    assert np.isclose(w.sum(),1) and np.isclose(b[m].sum(),.5)
    print(fold,len(m),x.patient.nunique(),100*m.mean(),100*w[m].sum(),s,e,ps,pe,multikeys,
          100*np.mean(abs(asym[m])>1e-7),sep=',')
