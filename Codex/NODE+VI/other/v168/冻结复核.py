"""比较每一折与已锁定 v165 的训练参数和窗外点/区间。只接受无标签查询。"""
from pathlib import Path
import pandas as pd,hashlib,sys,torch,numpy as np
from 误差诊断 import sha
i=int(sys.argv[1])
assert i in (168,169)
def version(i):
    return (Path(f"code/v{i}/代码实现{i}"),pd.read_csv(f"other/v{i}/预测冻结.csv",index_col="tag"))
v,t=version(i)
d,m=version(165)
print('tag,theta,scale,unchanged_outside,n_changed,max_abs_delta')
for tag,row in t.loc[t.index.str.contains('_N_')].iterrows():
    profile,arm,fold=tag.split('_',2)
    fold=fold.removesuffix('_control')
    q=v/f"data/{profile}/{fold}.query.csv"
    assert sha(q)==row.query==m.loc[tag,'query']
    x=pd.read_csv(q,float_precision='round_trip')
    assert 'MTX' not in x
    states=[]
    pred=[]
    for root,lock in [(d,m),(v,t)]:
        a=root/f"model/{tag}.pt"
        b=root/f"data/pred/{tag}.npy"
        assert sha(a)==lock.loc[tag,'weights'] and sha(b)==lock.loc[tag,'prediction']
        states.append(torch.load(a,map_location='cpu',weights_only=True)['state'])
        pred.append(np.load(b,allow_pickle=False))
    old,new=states
    assert set(new)==set(old)|({'warp','intensity'} if i==168 else {'warp'})
    assert all(torch.equal(old[k],new[k]) for k in old)
    outside=(x.TAD<=6)|(x.TAD>=15)
    if i==168:
        outside|=x.AMT_1==0
        train=v/f'data/{profile}/{fold}.fit.csv'
        assert sha(train)==pd.read_csv(f'other/v{i}/分折.csv',index_col='fold').loc[fold,profile+'_fit']
        f=pd.read_csv(train,usecols=lambda s:s=='group_id' or s.startswith(('AMT','duration','lag')),float_precision='round_trip').drop_duplicates("group_id")
        a,b,l=(f[[k+'_'+str(j) for j in range(3)]].to_numpy(np.float32).astype(float) for k in ['AMT','duration','lag'])
        h=np.abs(2*(a*(l+.5*b)).sum(1)/a.sum(1)/(b+l).max(1)-1)
        scale=np.sqrt(np.mean(h[h>1e-7]**2))
        np.testing.assert_allclose(new['intensity'].item(),scale,rtol=1e-11)
    else:
        scale=1.
    delta=np.abs(pred[1]-pred[0])
    assert (delta[outside]==0).all()
    print(tag,new['warp'].item(),scale,outside.sum(),sum(delta[:,0]>0.),delta[:,0].max(),sep=',')
