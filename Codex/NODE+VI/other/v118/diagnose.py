"""复核上一版冻结开发摘要。仅评价进程读取其持出映射与预测。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
old=O.parent/("v"+str(int(O.name[1:])-1))
sys.path.insert(0,str(old))
from compare import align, ARMS
from evaluate import sha
if not __debug__:
    raise RuntimeError("启用断言")
lock=pd.read_csv(old/"预测冻结.csv",index_col="tag")
reports=pd.read_csv(old/"分层指标.csv")
stats=reports.query('fold=="pooled" and weight=="obs"').set_index(["condition","scheme","stratum","arm"])
print("previous manifest",sha(old/"预测冻结.csv"))
for cond in ("full","reduced"):
    for s in ("r42","t","matched"):
        f=align(cond,s,lock)
        t=f.TAD
        bins={"all":t>=0,"0_6":t<=6,"6_15":(t>6)&(t<=15),"21_84":(t>21)&(t<=84),"gt84":t>84}
        for arm in ARMS:
            for name,mask in bins.items():
                a=f[mask]
                y=a.MTX.to_numpy()
                p=a[arm].to_numpy()
                ratio=p/y
                ss=((p-y)**2).sum()
                row=stats.loc[cond,s,name,arm]
                values=[len(y),1-ss/((y-y.mean())**2).sum(),ss,np.median(ratio),
                        100*np.mean((ratio>.5)&(ratio<2)),100*np.mean(abs(ratio-1))]
                np.testing.assert_allclose(row[["n","R2","SSE","median_ratio","H","MAPE"]].to_numpy(float),values,rtol=1e-9,atol=1e-9)
            if s!="matched":
                print(cond,s,arm,"n>84, median, 2-Fold",len(y),round(values[3],5),round(values[4],4))
        if cond=="full" and s=="r42":
            e=(f.base-f.MTX)**2
            m=~(f.base/f.MTX).between(.5,2,inclusive="neither")
            assert round(100*e[t<=6].sum()/e.sum(),2)==70.78
            assert (m[t>21].sum(),m.sum())==(2200,2456)
print("previous pooled and time strata PASS")
