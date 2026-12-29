"""固定 X 的向前训练折，比较候选损失函数的标量导数，不重训、不读持出标签。"""
import os, sys
import hashlib
import numpy as np
import pandas as pd
import torch
from pathlib import Path

O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v144/代码实现144"
os.environ.update(MTX_PROFILE="full", MTX_ARM="X")
sys.path.insert(0,str(V))
from data_process import create_dataset_tensors
from model import NeuroPK_Phase2,prior_point,prior_samples
plan=pd.read_csv(O/"分折.csv",index_col="fold")
ref=pd.read_csv(O/"reference.csv",index_col="tag")
torch.set_num_threads(1)
stats=[]
with torch.no_grad():
    for year in (2019,2021,2023):
        f=f"t{year}"
        path=V/"data/full"/(f+".fit.csv")
        tag="full_X_"+f
        weight=V/"model"/(tag+".pt")
        for src,expected in [(path,plan.loc[f,"full_fit"]),(weight,ref.loc[tag,"weights"])]:
            assert hashlib.sha256(src.read_bytes()).hexdigest()==expected
        frame=pd.read_csv(path,float_precision="round_trip")
        fit=torch.load(weight,map_location="cpu",weights_only=True)
        assert fit["task"]==tag
        network=NeuroPK_Phase2().eval()
        network.load_state_dict(fit["state"],strict=True)
        x,y=create_dataset_tensors(frame,fit["scaler"])
        e,w=prior_samples()
        ratio=(prior_point(network(x,e),w)/y).numpy()
        d=np.log(ratio)
        gx=d/np.hypot(d,.05)
        gd=ratio*(ratio-1)/np.hypot(ratio-1,.05)
        gn=np.where(ratio<=1,gx,gd)
        for scope,idx in [("all",frame.TAD>=0),("gt15",frame.TAD>15)]:
            for side,test in [("high",ratio>=2),("low",ratio<=.5)]:
                ii=idx&test
                h=frame.patient[ii]
                assert h.nunique()>=5
                row=dict(period=year,scope=scope,side=side,n=ii.sum(),patients=h.nunique())
                for a,g in [("X",gx),("D",gd),("asymmetric",gn)]:
                    mag=np.abs(g[ii])
                    fold=pd.Series(mag,index=h.index).groupby(h).sum()
                    row[a+"_mean"]=mag.mean()
                    row[a+"_top_fraction"]=fold.max()/fold.sum()
                stats.append(row)
z=pd.DataFrame(stats)
z.to_csv(O/"训练损失导数.csv",mode="x",index=False)
print(z[z.scope=="gt15"].round(4).to_string(index=False))
