"""核对新增的训练时期分组。只读去除结局的训练键和封存前开发表的索引。"""
from pathlib import Path
import numpy as np, pandas as pd, hashlib
v=Path('code/v172/代码实现172/data')
orig=Path('code/v165/代码实现165/data')
old=pd.read_csv('other/v165/分折.csv',index_col='fold')
new=pd.read_csv('other/v172/分折.csv',index_col='fold')
keep=old.columns.difference(['full_fit','reduced_fit'])
pd.testing.assert_frame_equal(old[keep],new[keep],check_exact=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(v/'tran_nn.csv')=='2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020'
meta=pd.read_csv(v/'tran_nn.csv',usecols=['obs','patient','group_id','TAD','year'],float_precision='round_trip').set_index(['group_id','TAD'])
assert meta.index.is_unique
print('fold,profile,cut,old_n,recent_n,old_keys,recent_keys,verified')
for f,row in new.iterrows():
    for p in ['full','reduced']:
        rel=f'{p}/{f}.fit.csv'
        assert sha(v/rel)==row[p+'_fit'] and sha(orig/rel)==old.loc[f,p+'_fit']
        x=pd.read_csv(v/rel,usecols=lambda s:s!='MTX',float_precision='round_trip')
        era=x.pop('era')
        ref=pd.read_csv(orig/rel,usecols=lambda s:s!='MTX',float_precision='round_trip')
        pd.testing.assert_frame_equal(x,ref,check_exact=True)
        y=meta.loc[pd.MultiIndex.from_frame(x[['group_id','TAD']])]
        assert hashlib.sha256(y.obs.to_numpy('<i8').tobytes()).hexdigest()==row.fit_obs
        counts=y.year.value_counts().sort_index().cumsum()
        k=(counts.iloc[:-1]-len(y)/2).abs().idxmin()
        np.testing.assert_array_equal(era,y.year.to_numpy()>k)
        n=x.patient.groupby(era).nunique()
        assert len(n)==2 and n.min()>=5
        assert 'era' not in pd.read_csv(v/f'{p}/{f}.query.csv',nrows=0)
        print(f,p,k,(era==0).sum(),era.sum(),n.loc[0],n.loc[1],True,sep=',')
