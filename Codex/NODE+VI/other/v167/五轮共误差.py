"""只核对已有的开发预测。无拟合，不导出行级信息。工作目录为 NODE+VI。"""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

def check(p,key):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==key
parts=[]
for fold in ['t2019','t2021','t2023']:
    preds=[]
    for i in range(143,168):
        o=Path(f'other/v{i}')
        d=Path(f'code/v{i}/代码实现{i}/data')
        manifest=pd.read_csv(o/'预测冻结.csv',index_col='tag')
        split=pd.read_csv(o/'分折.csv',index_col='fold').loc[fold]
        truth=d/'private'/(fold+'.csv')
        check(truth,split.held)
        g=pd.read_csv(truth,float_precision='round_trip')
        if i==143:
            frame=g
        pd.testing.assert_frame_equal(frame,g,check_exact=True)
        for a in (['base','D','X','N'] if i==143 else ['N']):
            tag='full_'+a+'_'+fold
            path=d/'pred'/(tag+'.npy')
            check(path,manifest.loc[tag,'prediction'])
            assert manifest.loc[tag,'obs']==split.query_obs
            preds.append(np.load(path,allow_pickle=False)[:,0])
    parts.append((frame,np.stack(preds,1)))
f=pd.concat([u[0] for u in parts],ignore_index=True)
p=np.concatenate([u[1] for u in parts])
assert f.obs.is_unique and p.shape==(3044,28)
y=f.MTX.to_numpy()
ss=np.sum((y-y.mean())**2)
low=p.min(1)
high=p.max(1)
d=np.maximum.reduce([low-y,y-high,y*0])
e=p-y[:,None]
print('SST',ss,'budget',.2*ss,'upper',1-d@d/ss,'min_corr',np.corrcoef(e.T)[np.triu_indices(28,1)].min())
for title,m in [('all',y>0),('0_6',f.TAD<=6),('6_15',(f.TAD>6)&(f.TAD<=15)),('gt15',f.TAD>15)]:
    print(title,'n',m.sum(),'below',sum(y[m]<low[m]),'above',sum(y[m]>high[m]),'SSE bound',d[m]@d[m],
          'under SSE bound',np.maximum(0,y[m]-high[m])@np.maximum(0,y[m]-high[m]),'D SSE',e[m,1]@e[m,1])
for fold in ['t2019','t2021','t2023']:
    z=pd.read_csv('code/v157/代码实现157/data/full/'+fold+'.fit.csv',float_precision='round_trip')
    y=z.MTX.to_numpy()
    print(fold,'train',len(y),'SD',y.std(),'early',sum(z.TAD<=6),'second',sum((z.TAD>6)&(z.TAD<=15)),
          'early share SS',np.sum((y[z.TAD<=15]-y.mean())**2)/np.sum((y-y.mean())**2))
