"""仅用历史 D 验证输入与既有汇总做时间敏感性分析，不按记录读入验证浓度。"""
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
    span=s[:,:,1:].sum(-1).amax(1)
    earliest=t.new_full((len(s),),float('inf')).scatter_reduce_(0,ix,t,reduce='amin')
    info=dict(t=t.numpy(),pred=p)
    for minutes in [.5,5,15,30]:
        a=torch.minimum(earliest,span.double()*.5).clamp_max(minutes/60)
        def change(sign):
            ratio=1+sign*a/span
            altered=s.clone()
            altered[:,:,1:]*=ratio[:,None,None]
            u=t-sign*a[ix]
            assert u.min()>=0 and torch.equal(altered[:,:,0],s[:,:,0])
            torch.testing.assert_close((span.double()+sign*a)[ix]+u,span.double()[ix]+t)
            return predict(altered,u)
        info[str(minutes)]=np.maximum(abs(change(-1)-p),abs(change(1)-p))
        info[str(minutes)+'cap']=(a[ix].numpy()<minutes/60-1e-10)
    sets.append(info)
allv={k:np.concatenate([g[k] for g in sets]) for k in sets[0]}
t=allv['t']
print("minutes,window,n,capped_n,L2,mean_abs_envelope,mean_relative_envelope_pct,R2_upper")
for z in [.5,5,15,30]:
    for r,m in [('all',t>=0),('0_6',t<=6),('6_15',(t>6)&(t<=15)),('gt15',t>15)]:
        bound=allv[str(z)][m]
        ss=results.loc[r]
        assert m.sum()==ss.n
        radius=np.linalg.norm(bound)
        upper=1-max(np.sqrt(ss.SSE)-radius,0)**2/ss.SST
        print(z,r,m.sum(),allv[str(z)+'cap'][m].sum(),radius,bound.mean(),100*np.mean(bound/allv['pred'][m]),upper,sep=',')
