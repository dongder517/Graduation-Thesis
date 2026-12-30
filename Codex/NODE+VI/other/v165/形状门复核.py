"""仅用历史 D 验证输入与既有汇总做形状门直接作用分析，不按记录读入验证浓度。"""
import sys,os,hashlib
from pathlib import Path
import torch,pandas as pd,numpy as np
o=Path('other/v158')
v=Path('code/v158/代码实现158')
os.environ.update(MTX_PROFILE='full',MTX_ARM='D')
sys.path.insert(0,str(v.resolve()))
from data_process import create_inputs
from model import NeuroPK_Phase2
from predict import prior_mean
torch.set_num_threads(1)
man=pd.read_csv(o/'预测冻结.csv',index_col='tag')
fs=pd.read_csv(o/'分折.csv',index_col='fold')
results=pd.read_csv(o/'分层指标.csv').query("profile=='full' and design=='t' and arm=='D' and fold=='pooled' and weight=='obs'").set_index('region')
def check(path,h):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h
sets=[]
for fold in ['t2019','t2021','t2023']:
    tag=f'full_D_{fold}'
    path=v/f'model/{tag}.pt'
    file=v/f'data/full/{fold}.query.csv'
    pred=v/f'data/pred/{tag}.npy'
    check(path,man.loc[tag,'weights'])
    check(file,fs.loc[fold,'full_query'])
    check(pred,man.loc[tag,'prediction'])
    src=pd.read_csv(file,float_precision='round_trip')
    assert 'MTX' not in src and 'patient' not in src
    w=torch.load(path,map_location='cpu',weights_only=True)
    net=NeuroPK_Phase2().eval().requires_grad_(False)
    net.load_state_dict(w["state"])
    x,c,s,ix,t=create_inputs(src,w["scaler"])
    def predict(segment=s,time=t):
        return prior_mean(net,(x,c,segment,ix,time)).numpy()
    p=predict()
    np.testing.assert_allclose(p,np.load(pred,allow_pickle=False)[:,0],rtol=1e-12)
    with torch.no_grad():
        net.net.gate.weight.zero_()
    neutral=predict()
    sets.append(dict(t=t.numpy(),p=p,neutral=neutral,multi=(s[ix,1,0]>0).numpy()))
allv={k:np.concatenate([g[k] for g in sets]) for k in sets[0]}
t=allv["t"]
print("region,protocol,n,relative_change_pct,L2,upper_R2")
for r,u in [('all',t>=0),('0_6',t<=6),('6_15',(t>6)&(t<=15)),('gt15',t>15)]:
    for name,which in [('all',t>=0),('single',~allv['multi']),('multi',allv['multi'])]:
        if r=='0_6' and name!='all':continue
        m=u&which
        if m.sum()<20 and name!='all':continue
        p=allv['p'][m]
        d=allv['neutral'][m]-p
        radius=np.linalg.norm(d)
        ss=results.loc[r]
        bound=1-max(np.sqrt(ss.SSE)-radius,0)**2/ss.SST if name=="all" else ""
        print(r,name,m.sum(),100*np.mean(abs(d/p)),radius,bound,sep=",")
