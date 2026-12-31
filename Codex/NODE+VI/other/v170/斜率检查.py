"""仅用训练折基线与已冻结权重检查残差正交性。不读浓度或评价标签。"""
from pathlib import Path
import os,sys,hashlib
import pandas as pd,numpy as np,torch
i=int(sys.argv[1])
assert i in [170,171]
os.environ.update(MTX_ARM='N',MTX_PROFILE=sys.argv[2])
v=Path(f"code/v{i}/代码实现{i}")
o=Path(f"other/v{i}")
sys.path.insert(0,str(v.resolve()))
from data_process import QUERY,create_inputs
from model import NeuroPK_Phase2
torch.set_num_threads(1)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
t=pd.read_csv(o/'预测冻结.csv',index_col='tag')
ref=pd.read_csv(o/'分折.csv',index_col='fold')
if sys.argv[2]=='full':
    print('tag,courses,b_mean,removed_slope,assigned_slope,measured_slope,residual_slope')
for tag,row in t.loc[t.index.str.startswith(sys.argv[2]+'_N_')].iterrows():
    profile,arm,fold=tag.split('_',2)
    fold=fold.removesuffix('_control')
    q=v/f"data/{profile}/{fold}.fit.csv"
    p=v/f"model/{tag}.pt"
    assert sha(q)==ref.loc[fold,profile+'_fit'] and sha(p)==row.weights
    data=pd.read_csv(q,usecols=QUERY,float_precision='round_trip')
    params=torch.load(p,map_location='cpu',weights_only=True)
    m=NeuroPK_Phase2().eval().requires_grad_(False)
    m.load_state_dict(params['state'],strict=True)
    assert not m.net.learn_projection
    x,c,s,idx,tad=create_inputs(data,params['scaler'])
    loc,r=m.net(x,c,s)
    b=np.log(c.numpy()[:,1].astype(float)/1.97)
    raw=m.net.head(m.net.static_encoder(x,c[:,-1].long()-1))[:,1].double().numpy()
    def slope(y):
        return np.linalg.lstsq(np.stack([b,np.ones_like(b)],1),y,rcond=None)[0][0]
    k=slope(raw)
    np.testing.assert_allclose([b.mean(),k],m.net.projection.numpy(),atol=2e-7,rtol=1.e-6)
    gamma=1. if i==170 else 1.+m.net.shift.item()
    actual=slope(loc[:,1].double().numpy())
    assert abs(actual-gamma)<2e-6
    print(tag,len(b),b.mean(),k,gamma,actual,actual-gamma,sep=',')
