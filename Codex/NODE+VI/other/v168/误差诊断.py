"""只读取各版已冻结且已完成评分的开发结果。组内少于五个键仅报计数。"""
import pandas as pd,numpy as np,hashlib,sys
from pathlib import Path
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(i,profile='full',prefix='t'):
    o=Path(f"other/v{i}")
    d=Path(f"code/v{i}/代码实现{i}/data")
    assert (o/'开发评价.md').is_file()
    m=pd.read_csv(o/'预测冻结.csv',index_col='tag')
    rows=[]
    for f,r in pd.read_csv(o/'分折.csv',index_col='fold').iterrows():
        if not f.startswith(prefix): continue
        item=m.loc[f'{profile}_N_{f}']
        a=d/f'private/{f}.csv'
        b=d/f'pred/{item.name}.npy'
        assert sha(a)==item.held==r.held and sha(b)==item.prediction
        g=pd.read_csv(a,float_precision='round_trip')
        assert hashlib.sha256(g.obs.to_numpy('<i8').tobytes()).hexdigest()==item.obs==r.query_obs
        rows.append(g.assign(fold=f,p=np.load(b,allow_pickle=False)[:,0]))
    g=pd.concat(rows,ignore_index=True)
    assert g.obs.is_unique and g.groupby('patient').fold.nunique().max()==1
    return g
def diagnostics(g):
    rows=[]
    for fold,u in [('all',g),*g.groupby('fold')]:
        for label,h in [('all',u),('single',u[u.multi==0]),('multi',u[u.multi==1])]:
            for k,b in [('0_6',h.TAD<=6),('6_15',h.TAD.gt(6)&h.TAD.le(15)),('gt15',h.TAD.gt(15))]:
                s=h[b]
                n=len(s)
                patients=s.patient.nunique()
                rec=dict(period=fold,scheme=label,window=k,n=n,patients=patients)
                if patients>=5:
                    e=s.p-s.MTX
                    a=e.groupby(s.patient).sum()
                    t=e.groupby(s.patient).size()
                    loo=(e.sum()-a)/(n-t)
                    sq=e*e
                    rec.update(bias=e.mean(),equal_patient=(a/t).mean(),median_ratio=(s.p/s.MTX).median(),
                       low_n=(e<0).sum(),under_sse=sq[e<0].sum(),over_sse=sq[e>0].sum(),
                       under_MAPE=100*(-e/s.MTX).clip(lower=0).mean(),over_MAPE=100*(e/s.MTX).clip(lower=0).mean(),
                       min_loo_bias=loo.min(),max_loo_bias=loo.max())
                rows.append(rec)
    return pd.DataFrame(rows)
if __name__=='__main__':
    diagnostics(load(int(sys.argv[1]))).to_csv(sys.stdout,index=False,float_format='%.6f')
