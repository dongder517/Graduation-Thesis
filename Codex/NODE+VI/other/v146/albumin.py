"""仅用三期向前训练协变量检查白蛋白支持和共线性，不读取浓度或未来患者。"""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v146/代码实现146"
plan=pd.read_csv(O/"分折.csv",index_col="fold")
rows=[]
for year in (2019,2021,2023):
    key=f"t{year}"
    src=V/"data/full"/(key+".fit.csv")
    assert hashlib.sha256(src.read_bytes()).hexdigest()==plan.loc[key,"full_fit"]
    cols=["ALB","Age","Cr","BSA2","BW","BUN","HCT","CLCR","eGFR1","Gender"]
    d=pd.read_csv(src,usecols=["patient","group_id"]+cols,float_precision="round_trip")
    assert d.drop_duplicates(["group_id"]+cols).group_id.is_unique
    u=d.drop_duplicates("group_id")
    scales=u[cols].std(ddof=0)
    assert scales.min()>0 and u.ALB.min()>0
    z=((u[cols]-u[cols].mean())/scales).to_numpy()
    y,X=z[:,0],z[:,1:]
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    projection=1-np.square(y-X@beta).sum()/np.square(y).sum()
    means=u.groupby("patient").ALB.transform("mean")
    variation=np.square(u.ALB-means).sum()/np.square(u.ALB-u.ALB.mean()).sum()
    rows.append(dict(period=year,courses=len(u),patients=u.patient.nunique(),mean_ALB=u.ALB.mean(),sd_ALB=scales.ALB,
                     linear_R2=projection,within_patient_share=variation))
z=pd.DataFrame(rows)
print(z.round(5).to_string(index=False))
z.to_csv(O/"白蛋白核查.csv",mode="x",index=False)
