"""冻结后独立检查候选序列化内容。只读模型与冻结清单，输出汇总。"""
import sys
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
i=int(sys.argv[1])
assert __debug__ and 143<=i<=147
root=Path(__file__).resolve().parents[2]
v=root/f"code/v{i}/代码实现{i}"
o=root/f"other/v{i}"
f=o/"预测冻结.csv"
def sha(x):
    return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(f)==(o/"runtime/frozen.sha256").read_text().split()[0]
lock=pd.read_csv(f,index_col="tag")
summary=[]
for p in ["full","reduced"]:
    changed=0
    slopes=[]
    count=0
    for name in lock.index:
        if not name.startswith(p+"_N_"):continue
        x=name.replace("_N_","_X_")
        def state(k):
            file=v/"model"/(k+".pt")
            assert sha(file)==lock.loc[k,"weights"]
            d=torch.load(file,map_location="cpu",weights_only=True)
            assert set(d)=={"task","state","scaler"} and d["task"]==k.removesuffix("_control")
            assert len(d["scaler"])==2 and np.asarray(d["scaler"]).shape==(2,9 if p=="full" else 3)
            s=d["state"]
            assert all(torch.isfinite(t).all() for t in s.values())
            assert not any(any(word in key for word in ["patient","posterior","occasion","beta"]) for key in s)
            assert hashlib.sha256(b"".join(k.encode()+t.numpy().tobytes() for k,t in s.items())).hexdigest()==lock.loc[k,"state"]
            return s
        a,b=state(name),state(x)
        if i==147 and p=="full":
            assert a["net.albumin"].numel()==1
            if not name.endswith("_control"):
                slopes.append(a["net.albumin"].item())
            del a["net.albumin"]
        assert set(a)==set(b) and all(a[k].shape==b[k].shape for k in b)
        count+=1
        if not name.endswith("_control"):
            changed+=int(lock.loc[name,"prediction"]!=lock.loc[x,"prediction"])
    assert count==19
    if i==147 and p=="reduced":assert changed==0
    summary.append(dict(input=p,verified=count,different_predictions=changed,extra_individual_states=0,
                        min_albumin=min(slopes,default=None),max_albumin=max(slopes,default=None)))
print(summary)
pd.DataFrame(summary).to_csv(o/"权重核验.csv",index=False,mode="x")
