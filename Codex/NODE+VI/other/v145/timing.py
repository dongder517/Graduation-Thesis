"""训练设计的时钟通路检查。仅载入 X 已冻结的权重和本折无标签查询字段。"""
import os, sys
import hashlib
import numpy as np
import pandas as pd
import torch
from pathlib import Path

O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v145/代码实现145"
os.environ.update(MTX_PROFILE="full", MTX_ARM="X")
sys.path.insert(0,str(V))
from data_process import create_inputs, QUERY
from model import NeuroPK_Phase2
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
        frame=pd.read_csv(path,usecols=QUERY,float_precision="round_trip")[QUERY]
        fit=torch.load(weight,map_location="cpu",weights_only=True)
        assert fit["task"]==tag
        net=NeuroPK_Phase2().eval()
        net.load_state_dict(fit["state"],strict=True)
        static,clinical,seg,ids,t=create_inputs(frame,fit["scaler"])
        loc,rates=net.net(static,clinical,seg)
        # 固定每个患者的基线，把所有疗程的段改为相同的三小时匀速输注
        synthetic=torch.zeros_like(seg)
        synthetic[:,0,0]=1.
        synthetic[:,0,1]=3.
        fixed_loc,uniform=net.net(static,clinical,synthetic)
        torch.testing.assert_close(loc,fixed_loc,atol=0,rtol=0)
        amt,d,g=seg.unbind(-1)
        span=(d+g).amax(1)
        center=(amt*(g+.5*d)).sum(1)/amt.sum(1)
        J=torch.stack([torch.ones_like(span),(span/3).log(),2*center/span-1],1).double().numpy()
        assert np.linalg.matrix_rank(J)==3
        for key,idx in [('early',slice(1,6)),('late',slice(6,None))]:
            a=rates[:,idx].double().log().numpy()
            b=uniform[:,idx].double().log().numpy()
            fit_rates=J@np.linalg.lstsq(J,a,rcond=None)[0]
            den=np.sum((a-a.mean(axis=0))**2)
            assert den>0
            stats.append(dict(period=year,scope=key,courses=len(a),linear_shape_R2=1-np.square(a-fit_rates).sum()/den,
                              observed_sd_rms=np.sqrt(a.var(axis=0).mean()),
                              common_shape_sd_rms=np.sqrt(b.var(axis=0).mean()),
                              change_rms=np.sqrt(np.mean((b-a)**2))))
z=pd.DataFrame(stats)
z.to_csv(O/"时钟核查.csv",mode="x",index=False)
print(z.round(5).to_string(index=False))
