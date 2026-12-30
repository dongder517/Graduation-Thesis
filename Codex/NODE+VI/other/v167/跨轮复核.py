"""评分后固定预测按患者成簇配对，与上一批候选中向前 R² 最高的 v159 对照。"""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

def check(path,h):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h

versions=[159,163,164,165,166,167]
values=[]
for i in versions:
    o=Path(f"other/v{i}")
    v=Path(f"code/v{i}/代码实现{i}/data")
    assert (o/"开发评价.md").is_file()
    plan=pd.read_csv(o/"分折.csv",index_col="fold")
    manifest=pd.read_csv(o/"预测冻结.csv",index_col="tag")
    tables=[]
    for f in ["t2019","t2021","t2023"]:
        path=v/f"private/{f}.csv"
        check(path,plan.loc[f,"held"])
        g=pd.read_csv(path,float_precision="round_trip")
        tag=f"full_N_{f}"
        p=v/f"pred/{tag}.npy"
        check(p,manifest.loc[tag,"prediction"])
        assert plan.loc[f,"query_obs"]==manifest.loc[tag,"obs"]
        g["p"]=np.load(p,allow_pickle=False)[:,0]
        tables.append(g)
    frame=pd.concat(tables,ignore_index=True)
    pred=frame.pop("p").to_numpy()
    if i==159:
        ref=frame
        assert len(frame)==3044 and frame.obs.is_unique and frame.patient.nunique()==505
    pd.testing.assert_frame_equal(frame,ref,check_exact=True)
    y=frame.MTX.to_numpy()
    q=pred/y
    mat=np.stack([np.ones_like(y),y,y*y,(pred-y)**2,((q>.5)&(q<2))*100.,abs(q-1)*100.],axis=1)
    values.append(pd.DataFrame(mat).groupby(frame.patient,sort=True).sum().to_numpy())
    reported=pd.read_csv(o/"分层指标.csv").query("profile=='full' and weight=='obs' and arm=='N' and design=='t' and region=='all' and fold=='pooled'")
    n,t,s,e,h,m=values[-1].sum(0)
    np.testing.assert_allclose([1-e/(s-t*t/n),h/n,m/n],reported[['R2','H','MAPE']].to_numpy()[0],rtol=1e-10)

rng=np.random.default_rng(20261226)
w=np.vstack((np.ones(505),rng.multinomial(505,np.full(505,1/505),size=5000)))
n,t,s,e,h,m=(w@np.stack(values)).transpose(2,0,1)
sst=s-t*t/n
assert (sst>0).all()
print("version,reference,metric,delta,low95,high95")
for k,score in zip(('R2','H','MAPE'),(1-e/sst,h/n,m/n)):
    for i,x in zip(versions[1:],score[1:]-score[:1]):
        lo,hi=np.quantile(x[1:],[.025,.975])
        print(i,159,k,x[0],lo,hi,sep=',')
    paired=score[-1]-score[-2]
    a,b=np.quantile(paired[1:],[.025,.975])
    print(167,166,k,paired[0],a,b,sep=',')
