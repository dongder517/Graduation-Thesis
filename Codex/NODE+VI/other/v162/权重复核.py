"""在各轮检查完成后独立调用。仅输出总数，载入同版本实际模型定义。"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

here = Path(__file__).resolve().parent
root = here.parents[1]
i, profile = int(sys.argv[1]), sys.argv[2]
assert __debug__ and 158 <= i <= 162 and profile in ("full","reduced")
o = root/f"other/v{i}"
v = root/f"code/v{i}/代码实现{i}"
sys.path.insert(0,str(v))
os.environ.update(MTX_PROFILE=profile,MTX_ARM="N")
from model import NeuroPK_Phase2
from data_process import QUERY,features,_cfg


def digest(x):
    return hashlib.sha256(x).hexdigest()


for f in [o/'锁定.sha256',o/'runtime/frozen.sha256',o/'runtime/checked.sha256']:
    for line in f.read_text().splitlines():
        h,path = line.split("  ",1)
        assert digest((root/path).read_bytes())==h

dev = v/'data/tran_nn.csv'
assert digest(dev.read_bytes())=='2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020'
meta = pd.read_csv(dev, usecols=["patient","obs","year","first_year","group_id","TAD"],
                   float_precision="round_trip").set_index(["group_id","TAD"])
assert meta.index.is_unique and meta.obs.is_unique
assert set(_cfg["data"]["test_ranks"]).isdisjoint(meta.patient)
folds = pd.read_csv(o/'分折.csv', index_col='fold')
records = pd.read_csv(o/'预测冻结.csv',index_col='tag')
audit = pd.read_csv(o/'访问记录.csv')
assert len(audit)==76 and audit.verified.all() and len(records)==152
assert len(folds)==18 and pd.read_csv(o/'负控.csv').unchanged.all()
model = NeuroPK_Phase2()
checked = different = 0
for fold, row in folds.iterrows():
    train = v/f"data/{profile}/{fold}.fit.csv"
    query = v/f"data/{profile}/{fold}.query.csv"
    assert digest(train.read_bytes())==row[profile+"_fit"]
    assert digest(query.read_bytes())==row[profile+"_query"]
    x = pd.read_csv(train,usecols=QUERY+['patient'],float_precision="round_trip")
    q = pd.read_csv(query,float_precision="round_trip")
    assert list(q)==QUERY
    assert set(q.columns).isdisjoint({"patient","MTX","first","obs","year","first_year","multi","posterior"})
    tr = meta.loc[pd.MultiIndex.from_frame(x[['group_id','TAD']])]
    va = meta.loc[pd.MultiIndex.from_frame(q[['group_id','TAD']])]
    assert np.array_equal(tr.patient,x.patient) and set(tr.patient).isdisjoint(va.patient)
    assert set(tr.obs).isdisjoint(va.obs) and set(x.group_id).isdisjoint(q.group_id)
    assert digest(tr.obs.to_numpy("<i8").tobytes())==row.fit_obs
    assert digest(va.obs.to_numpy("<i8").tobytes())==row.query_obs
    if fold.startswith('t'):
        year=int(fold[1:])
        assert tr.year.max()<year and va.year.between(year,year+1).all()
        assert va.first_year.between(year,year+1).all()
    unique=x.drop_duplicates("group_id")[features].to_numpy(dtype=float)
    target = np.stack([unique.mean(0),unique.std(0,ddof=0)])
    for suffix in (["","_control"] if fold=="r42_0" else [""]):
        task=f"{profile}_N_{fold}"
        tag=task+suffix
        rec=records.loc[tag]
        ref=records.loc[tag.replace("_N_","_D_")]
        assert ref.initial==rec.initial and ref.scaler==rec.scaler
        checkpoint=v/f"model/{tag}.pt"
        assert digest(checkpoint.read_bytes())==rec.weights
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert set(state)=={"task","scaler","state"} and state["task"]==task
        assert digest(json.dumps(state["scaler"]).encode())==rec.scaler
        np.testing.assert_allclose(state["scaler"],target,atol=1.e-10,rtol=1.e-12)
        model.load_state_dict(state["state"],strict=True)
        assert not any("posterior" in k.lower() or "patient_id" in k for k in state["state"])
        assert digest(b"".join(k.encode()+x.numpy().tobytes() for k,x in state["state"].items()))==rec.state
        pred=v/f"data/pred/{tag}.npy"
        assert digest(pred.read_bytes())==rec.prediction
        if suffix:
            assert rec.state==records.loc[task,"state"] and rec.prediction==records.loc[task,"prediction"]
        elif rec.prediction!=ref.prediction:
            different+=1
        if i==162:
            other=tag.replace("_N_","_D_")
            old=v/f"model/{other}.pt"
            assert digest(old.read_bytes())==ref.weights
            hist=torch.load(old,map_location="cpu",weights_only=True)["state"]
            assert set(hist)|{"net.span_slope"}==set(state["state"])
            assert all(torch.equal(hist[k],state["state"][k]) for k in hist)
            old_pred=v/f"data/pred/{other}.npy"
            assert digest(old_pred.read_bytes())==ref.prediction
            base_pred=np.load(old_pred,allow_pickle=False)
            new_pred=np.load(pred,allow_pickle=False)
            late=q.TAD.to_numpy()>=16.
            assert late.any()
            np.testing.assert_allclose(base_pred[late],new_pred[late],atol=1.e-12,rtol=1.e-11)
        checked+=1
assert checked==19
print(f"{i},{profile},{len(folds)},{checked},{different},0")
