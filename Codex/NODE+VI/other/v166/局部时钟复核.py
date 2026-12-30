"""封存后检查局部时钟。训练表不读浓度，查询也无浓度。"""
from pathlib import Path
import sys,os,hashlib
import numpy as np,pandas as pd,torch
i=int(sys.argv[1])
profile=sys.argv[2]
assert profile in ('full','reduced') and i in (166,167)
o=Path(f'other/v{i}')
v=Path(f'code/v{i}/代码实现{i}')
sys.path.insert(0,str(v.resolve()))
os.environ.update(MTX_ARM='N',MTX_PROFILE=profile)
from model import NeuroPK_Phase2
from data_process import QUERY,create_inputs
from predict import prior_mean
torch.set_num_threads(1)
manifest=pd.read_csv(o/'预测冻结.csv',index_col='tag')
folds=pd.read_csv(o/'分折.csv',index_col='fold')
def check(path,d):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==d
if profile=='full':
    print('profile,fold,control,theta,mean_log_rate,sd_log_rate,n_ge15,max_abs_diff_ge15,max_abs_change')
for f,row in folds.iterrows():
    fit=v/f'data/{profile}/{f}.fit.csv'
    q=v/f'data/{profile}/{f}.query.csv'
    check(fit,row[profile+'_fit'])
    check(q,row[profile+'_query'])
    train=pd.read_csv(fit,usecols=QUERY,float_precision='round_trip')
    query=pd.read_csv(q,float_precision='round_trip')
    assert list(query)==QUERY
    for suffix in (['','_control'] if f=='r42_0' else ['']):
        states,preds=[],[]
        for arm in ['D','N']:
            tag=f'{profile}_{arm}_{f}'+suffix
            rec=manifest.loc[tag]
            path=v/f'model/{tag}.pt'
            p=v/f'data/pred/{tag}.npy'
            check(path,rec.weights)
            check(p,rec.prediction)
            states.append(torch.load(path,map_location='cpu',weights_only=True))
            preds.append(np.load(p,allow_pickle=False))
        old,new=[m['state'] for m in states]
        assert set(old)|{'rate_scale','warp'}==set(new) and all(torch.equal(old[k],new[k]) for k in old)
        assert states[0]['scaler']==states[1]['scaler']
        m=NeuroPK_Phase2().eval().requires_grad_(False)
        m.load_state_dict(new,strict=True)
        scale=states[1]['scaler']
        clinical=create_inputs(train,scale)[1]
        typical=m.net.typical(clinical)
        y=(typical[:,0]-typical[:,1]).double().numpy()
        np.testing.assert_allclose(new['rate_scale'].numpy(),[y.mean(),y.std()],atol=1e-12,rtol=1e-12)
        inputs=create_inputs(query,scale)
        np.testing.assert_allclose(prior_mean(m,inputs).numpy(),preds[1][:,0],atol=1e-11,rtol=1e-10)
        late=query.TAD.to_numpy()>=15.
        assert late.any()
        np.testing.assert_allclose(preds[0][late],preds[1][late],rtol=1e-11,atol=1e-12)
        diff=abs(preds[1]-preds[0])
        print(profile,f,int(bool(suffix)),float(new['warp']),y.mean(),y.std(),late.sum(),diff[late].max(),diff[:,0].max(),sep=',')
