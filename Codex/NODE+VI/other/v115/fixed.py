"""先 --lock 打印无标签摘要并归档，再 --score 做一次统一评分。运行位置为选中实现目录。"""
from pathlib import Path
import hashlib
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path.cwd()))
import data_process as dp
import main
from model import NeuroPK_Phase2
from predict import WEIGHTS, predict_test

BASE = Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.manual_seed(42)


def digest(fixed, pred):
    files = sorted([Path("config.json"), *Path.cwd().glob("*.py"), Path("model/folds.pt"),
                    Path("data/tran_nn.csv"), Path("data/test_nn.csv")])
    assert len(files)==10
    lines = [f"|{p.relative_to(Path.cwd()) if p.is_absolute() else p}|{hashlib.sha256(p.read_bytes()).hexdigest()}|"
             for p in files]
    buf = np.column_stack([fixed.obs.to_numpy(),pred]).astype("<f8").tobytes()
    return "\n".join(lines+[f"|blind|{hashlib.sha256(buf).hexdigest()}|"])


def blind():
    original = pd.read_csv
    def guard(path,*args,**kw):
        if Path(path) == dp.RAW:
            assert not set(kw["usecols"]) & {"MTX","7-OH MTX"}
        else:
            assert Path(path).name in {"test_nn.csv"}
        return original(path,*args,**kw)
    with patch.object(pd,"read_csv",guard), patch.object(main,"fit_base",side_effect=AssertionError):
        fixed,p = main.fixed_predictions()
    assert not {"MTX","7-OH MTX"} & set(fixed)
    assert np.isfinite(p).all() and min(p)>0 and len(p)==583
    return fixed,p


def invariant(fixed,p):
    f=fixed[dp.QUERY].reset_index(drop=True)
    ensemble=[]
    with patch.object(pd,"read_csv",side_effect=AssertionError):
        for state,scaler in torch.load(WEIGHTS,weights_only=True):
            m=NeuroPK_Phase2()
            m.load_state_dict(state)
            pred=predict_test(m,f,scaler)
            ensemble.append(pred)
            other=f.copy()
            other["group_id"]=-pd.factorize(other.group_id)[0]-2
            for subset in np.array_split(np.random.default_rng(42).permutation(len(f)),9):
                np.testing.assert_allclose(predict_test(m,other.iloc[subset],scaler),pred[subset],rtol=3e-5,atol=1e-10)
            # 每个查询独立成一个疗程，禁用任何同一疗程的其他采样行上下文。
            other["group_id"]=np.arange(len(other))
            np.testing.assert_allclose(predict_test(m,other,scaler),pred,rtol=3e-5,atol=1e-10)
            for name in ["CL", "MTX", "7-OH MTX", "patient", "year"]:
                try:
                    predict_test(m,f.iloc[:1].assign(**{name:0}),scaler)
                except ValueError:
                    pass
                else:
                    raise AssertionError(name)
    np.testing.assert_array_equal(np.mean(ensemble,axis=0),p)


def check(f,p):
    y=f.MTX.to_numpy()
    ids,ix=np.unique(f.patient,return_inverse=True)
    assert len(ids)==76
    hit=(p/y>.5)&(p/y<2)
    err=np.abs(p/y-1)
    ss=np.square(p-y).sum()
    total=np.square(y-y.mean()).sum()
    print("n R2 twofold% hits MAPE% SSE SST gap", len(f),1-ss/total,100*hit.mean(),hit.sum(),
          100*err.mean(),ss,total,ss-.2*total)
    blocks = np.stack([np.bincount(ix,weights=w) for w in
                       [np.ones(len(ix)),y,y*y,(p-y)**2,hit,err]],1)
    boot=np.random.default_rng(20261226).integers(len(ids),size=(5000,len(ids)))
    n,s,s2,e,h,r=blocks[boot].sum(axis=1).T
    assert np.all(s2>s*s/n)
    print("95% patient bootstrap",np.quantile(np.stack([1-e/(s2-s*s/n),100*h/n,100*r/n]),[.025,.975],axis=1))
    return 1-ss/total>=.8 and hit.mean()>320/578 and 100*err.mean()<65.46704084


if __name__=="__main__":
    assert sys.argv[1:] in (["--lock"], ["--score"])
    fixed,p=blind()
    hashes=digest(fixed,p)
    if sys.argv[1]=="--lock":
        invariant(fixed,p)
        print(hashes)
    else:
        assert hashes in (BASE/"冻结记录.md").read_text()
        original=pd.read_csv
        reads=[]
        def guard(path,*args,**kw):
            if Path(path)==dp.RAW:
                assert "7-OH MTX" not in kw["usecols"]
                if "MTX" in kw["usecols"]:
                    assert reads == ["pred"]
                    assert kw["usecols"] == ["MTX"]
                    assert {i for i in range(1,10941) if not kw["skiprows"](i)} == set(fixed.line)
                    reads.append(583)
            else:
                assert Path(path).name=="test_nn.csv"
            return original(path,*args,**kw)
        predict=main.predict_saved
        def verify(frame):
            pred=predict(frame)
            np.testing.assert_array_equal(pred,p)
            reads.append("pred")
            return pred
        with patch.object(pd,"read_csv",guard), patch.object(main,"predict_saved",verify), \
                patch.object(main,"fit_base",side_effect=AssertionError):
            f,out=main.score_fixed()
        assert reads == ["pred",583]
        legacy=~f.obs.isin(dp._DATA["legacy_extra"])
        ok=[check(f,p),check(f[legacy],p[legacy])]
        print("order",reads,"eligible",all(ok))
