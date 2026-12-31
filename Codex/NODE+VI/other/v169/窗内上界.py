"""评价后可达性分析，仅 v165 开发折。绝不输出预测或学习系数。"""
from pathlib import Path
import os,sys,hashlib
import pandas as pd,numpy as np,torch
v=Path("code/v165/代码实现165")
o=Path("other/v165")
os.environ.update(MTX_ARM="N",MTX_PROFILE="full")
sys.path.insert(0,str(v.resolve()))
from data_process import create_inputs,QUERY
from model import NeuroPK_Phase2
from predict import prior_mean
torch.set_num_threads(1)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def frozen(f):
    rec=pd.read_csv(o/'预测冻结.csv',index_col='tag').loc['full_N_'+f]
    query=v/f'data/full/{f}.query.csv'
    path=v/f'model/full_N_{f}.pt'
    pred=v/f'data/pred/full_N_{f}.npy'
    assert digest(query)==rec.query and digest(path)==rec.weights and digest(pred)==rec.prediction
    state=torch.load(path,map_location='cpu',weights_only=True)
    m=NeuroPK_Phase2().eval()
    m.load_state_dict(state['state'],strict=True)
    q=pd.read_csv(query,float_precision="round_trip")
    assert list(q)==QUERY
    x,c,s,j,t=create_inputs(q,state['scaler'])
    def point(time):
        return prior_mean(m,(x,c,s,j,time)).numpy()
    p=np.load(pred,allow_pickle=False)[:,0]
    np.testing.assert_allclose(point(t),p,rtol=1e-10,atol=1e-12)
    h=torch.where((t>6)&(t<15),torch.minimum(t-6,15-t),torch.zeros_like(t))
    L=point(t+h)
    U=point(t-h)
    assert (L<=p+1e-10).all() and (U>=p-1e-10).all()
    return t.numpy(),L,U,p,rec
result={f:frozen(f) for f in ['t2019','t2021','t2023']}
# 固定上下界后才在评分端关联真值。
parts=[]
for f,(t,L,U,p,rec) in result.items():
    a=v/f'data/private/{f}.csv'
    assert digest(a)==rec.held
    labels=pd.read_csv(a,float_precision='round_trip')
    np.testing.assert_array_equal(t,labels.TAD)
    assert hashlib.sha256(labels.obs.to_numpy('<i8').tobytes()).hexdigest()==rec.obs
    y=labels.MTX.to_numpy()
    parts.append(pd.DataFrame(dict(y=y,t=t,sse=(p-y)**2,lower=np.maximum.reduce([L-y,y-U,y*0])**2)))
r=pd.concat(parts,ignore_index=True)
sst=((r.y-r.y.mean())**2).sum()
a=r[(r.t>6)&(r.t<15)]
b=r[(r.t<=6)|(r.t>=15)]
assert np.isclose(b.lower.sum(),b.sse.sum()) and np.isclose(sst,811609.322458)
print('n_open,n_outside,SST,fixed_SSE,open_original_SSE,open_minimum_SSE,R2_upper')
print(len(a),len(b),sst,b.sse.sum(),a.sse.sum(),a.lower.sum(),1-r.lower.sum()/sst,sep=',')
