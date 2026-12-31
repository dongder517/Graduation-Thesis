"""仅在上轮完成封存和独立复算后复查已发表的上轮指标。"""
from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd

i=int(sys.argv[1])
assert 168<=i<=172 and __debug__
root=Path(__file__).resolve().parents[2]
o=root/f"other/v{i}"
v=root/f"code/v{i}/代码实现{i}"
assert (o/"开发评价.md").exists()
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

manifest=pd.read_csv(o/"预测冻结.csv",index_col="tag")
folds=pd.read_csv(o/"分折.csv",index_col="fold")
old=pd.read_csv(o/"分层指标.csv").query("weight=='obs' and fold=='pooled'").set_index(["profile","design","region","arm"])
assert len(manifest)==152
rows=[]
for profile in ["full","reduced"]:
    for design in ["t","r42","r43","r44"]:
        parts=[]
        for name,k in folds[folds.index.str.startswith(design)].iterrows():
            p=v/"data/private"/(name+".csv")
            assert digest(p)==k.held
            frame=pd.read_csv(p,float_precision="round_trip")
            assert hashlib.sha256(frame.obs.to_numpy("<i8").tobytes()).hexdigest()==k.query_obs
            for a in ["base","D","X","N"]:
                key=f"{profile}_{a}_{name}"
                weights=v/f"model/{key}.pt"
                pred=v/f"data/pred/{key}.npy"
                item=manifest.loc[key]
                assert digest(weights)==item.weights and digest(pred)==item.prediction and item.obs==k.query_obs
                frame[a]=np.load(pred,allow_pickle=False)[:,0]
            parts.append(frame)
        f=pd.concat(parts,ignore_index=True)
        assert f.obs.is_unique
        for w,g in [("all",f),("0_6",f[f.TAD<=6]),("6_15",f[(f.TAD>6)&(f.TAD<=15)]),("gt15",f[f.TAD>15])]:
            y=g.MTX.to_numpy()
            for a in ["base","D","X","N"]:
                p=g[a].to_numpy()
                ref=old.loc[profile,design,w,a]
                e=p-y
                score=[1-e@e/np.sum((y-y.mean())**2),100*np.mean((p>y/2)&(p<y*2)),100*np.mean(abs(e)/y),e@e]
                np.testing.assert_allclose(score,ref[["R2","H","MAPE","SSE"]].to_numpy(float),rtol=1e-10,atol=1e-9)
                rows.append([profile,design,w,a,*score])
assert len(rows)==128
print("128 groups rechecked")
print(pd.DataFrame(rows,columns=["profile","design","window","arm","R2","H","MAPE","SSE"]).query("profile=='full' and design=='t' and arm=='N'").round(6).to_string(index=False))
