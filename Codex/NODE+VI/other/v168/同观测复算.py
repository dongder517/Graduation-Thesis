"""各版正式评分完成后，从冻结预测计算与 v165 的配对差。不得作为拟合输入。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from 误差诊断 import load,diagnostics
def summarize(f,profile,design,label):
    if f.patient.nunique()<5:
        return dict(profile=profile,design=design,window=label,n=len(f),patients=f.patient.nunique())
    y=f.MTX.to_numpy()
    mat=[np.ones(len(y)),y,y*y]
    for col in ['ref','p']:
        p=f[col].to_numpy()
        e=p-y
        mat.extend([e**2,100.*((p>.5*y)&(p<2*y)),100*abs(e)/y,e])
    a=pd.DataFrame(np.stack(mat,1)).groupby(f.patient.to_numpy(),sort=True).sum().to_numpy()
    k=len(a)
    rng=np.random.default_rng(20261226)
    w=rng.multinomial(k,np.full(k,1/k),size=5000)
    z=np.vstack((a.sum(0),w@a))
    n=z[:,0]
    sst=z[:,2]-z[:,1]**2/n
    sse,h,m,b=(z[:,7:11]-z[:,3:7]).T
    out=dict(profile=profile,design=design,window=label,n=len(f),patients=k)
    for name,values in zip(['dSSE','dR2','dH','dMAPE','dBias'],[sse,np.divide(-sse,sst,out=np.full(len(n),np.nan),where=sst>1e-9),h/n,m/n,b/n]):
        assert np.isfinite(values[0])
        out[name]=values[0]
        keep=np.isfinite(values[1:])
        out[name+'_low'],out[name+'_high']=np.quantile(values[1:][keep],[.025,.975])
        if name=='dR2':
            out['valid_R2']=keep.sum()
    return out
if __name__=='__main__':
    i=int(sys.argv[1])
    assert 168<=i<=172
    rows=[]
    o=Path(f"other/v{i}")
    for p in ['full','reduced']:
        for d in ['t','r42']:
            a=load(165,p,d)
            b=load(i,p,d)
            pd.testing.assert_frame_equal(a.drop(columns='p'),b.drop(columns='p'),check_exact=True)
            b['ref']=a.p
            if (p,d)==('full','t'):
                diagnostics(b).to_csv(o/'误差分解.csv',index=False,mode='x')
            for name,mask in [('all',b.TAD>=0),('0_6',b.TAD<=6),('6_15',(b.TAD>6)&(b.TAD<=15)),('gt15',b.TAD>15)]:
                rows.append(summarize(b[mask],p,d,name))
    z=pd.DataFrame(rows)
    z.to_csv(o/'相对v165.csv',index=False,mode='x',float_format='%.13g')
    u=z.query("profile=='full' and design=='t'").set_index('window')
    print(u[['dSSE','dR2','dH','dMAPE','dBias']].round(6).to_string())
    print('Original screen:',pd.read_csv(o/'判定.csv').accept.any(),'v165 extra:',u.loc['0_6','dSSE']<=0 and u.loc['6_15','dSSE']<0 and u.loc['all','dR2']>0)
