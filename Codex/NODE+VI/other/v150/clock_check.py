"""盲态读取三个训练设计的 X 与 N 权重，核对结点包络与累计时钟。"""
from pathlib import Path
import hashlib
import os,sys
import pandas as pd
import numpy as np
import torch
o=Path(__file__).resolve().parent
v=o.parents[1]/'code/v150/代码实现150'
sys.path.insert(0,str(v))
os.environ.update(MTX_ARM="X",MTX_PROFILE="full")
from data_process import create_inputs,QUERY,_cfg
import model
def check(f,key):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==key
file=o/'预测冻结.csv'
check(file,(o/'runtime/frozen.sha256').read_text().split()[0])
ref=pd.read_csv(file,index_col='tag')
plan=pd.read_csv(o/'分折.csv',index_col='fold')
cl,vc,vp,q=_cfg['model']['pk_init']
beta=np.linalg.eigvalsh(np.array([[(cl+q)/vc,-q/np.sqrt(vc*vp)],[-q/np.sqrt(vc*vp),q/vp]]))[0]
rows=[]
for year in (2019,2021,2023):
    name=f"t{year}"
    src=v/'data/full'/(name+'.fit.csv')
    check(src,plan.loc[name,'full_fit'])
    f=pd.read_csv(src,usecols=QUERY,float_precision='round_trip')
    for arm in ['X','N']:
        key=f'full_{arm}_{name}'
        src=v/'model'/(key+'.pt')
        check(src,ref.loc[key,'weights'])
        w=torch.load(src,weights_only=True,map_location='cpu')
        assert w['task']==key
        inputs=create_inputs(f[QUERY],w['scaler'])
        model.ARM=arm
        m=model.NeuroPK_Phase2()
        m.load_state_dict(w['state'],strict=True)
        m.eval().requires_grad_(False)
        act=[]
        hook=m.net.velocity.register_forward_hook(lambda layer,x,y:act.append(y.double().numpy()))
        loc,r=m.net(*inputs[:3])
        hook.remove()
        H=m.ode_solver.knots.numpy()
        mask=np.exp(-beta*H[1:]) if arm=='N' else np.ones(len(H)-1)
        raw=np.exp(np.tanh(act[0]))
        np.testing.assert_allclose(1+mask*(raw-1),r.numpy()[:,1:],rtol=2e-7,atol=2e-7)
        for j,t in enumerate(H[1:]):
            speed=r[:,j+1].double()
            tau=m.ode_solver.clock(r,torch.arange(len(r)),torch.full((len(r),),float(t),dtype=torch.float64))
            rows.append(dict(year=year,arm=arm,n=len(loc),time=t,
                attenuation=mask[j],mean_abs=(speed-1).abs().mean().item(),
                raw_abs=np.abs(raw[:,j]-1).mean(),speed_sd=speed.std(unbiased=False).item(),
                tau_abs=(tau-t).abs().mean().item(),tau_bias=(tau-t).mean().item(),
                CL_geom=loc[:,0].double().mean().exp().item()))
z=pd.DataFrame(rows)
assert len(z)==54
z.to_csv(o/'时钟核验.csv',index=False,mode='x')
print(z[z.time.isin([8,64,256])].round(5).to_string(index=False))
