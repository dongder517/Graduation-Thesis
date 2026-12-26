"""One frozen post-development assessment. Run from the selected code directory."""
from pathlib import Path
import sys
import hashlib
from unittest.mock import patch
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(Path.cwd()),str(HERE.parent/"v25")]
import main
import full_audit as guard


def job(args):
    i,raw,b,held,external=args
    assert not set(external.ID2) & (set(raw.ID2)|set(held.ID2))
    assert not set(raw.ID2) & set(held.ID2)
    assert external.index.equals(pd.Index(guard.manifest.iloc[:,0]))
    fit,predict=main.fit_base,main.predict_test
    calls=[]
    def guarded_fit(f):
        assert f.index.equals(raw.index) and set(f.ID2)==set(raw.ID2)
        np.testing.assert_array_equal(f.MTX,raw.MTX)
        calls.append("train")
        return fit(f)
    def guarded_predict(m,f):
        assert not set(f.ID2)&set(raw.ID2)
        assert not {"MTX","7-OH MTX"}&set(f)
        out=predict(m,f)
        if f.index.equals(external.index):
            calls.append("external")
            for col in ("MTX","7-OH MTX"):
                try:
                    predict(m,f.assign(**{col:1.}))
                except ValueError:
                    pass
                else:
                    raise AssertionError("label accepted")
            changed=f.assign(ID2=-pd.factorize(f.ID2)[0]-1,group_id=-pd.factorize(f.group_id)[0]-1,
                             stamp=pd.Timestamp("1980-01-01"),start=pd.Timestamp("1970-01-01")).reset_index(drop=True)
            for ix in np.array_split(np.random.default_rng(i).permutation(len(f)),7):
                np.testing.assert_allclose(predict(m,changed.iloc[ix]),out[ix],rtol=3e-5,atol=1e-9)
            for j in range(len(f)):
                np.testing.assert_allclose(predict(m,changed.iloc[[j]]),out[[j]],rtol=3e-5,atol=1e-9)
        else:
            assert f.index.equals(held.index)
            calls.append("held")
        return out
    with patch.object(pd,"read_csv",side_effect=AssertionError("worker read a file")), \
         patch.object(main,"fit_base",guarded_fit),patch.object(main,"predict_test",guarded_predict):
        result=guard.worker(args)
    assert calls==["train","held","external"]
    return result


if __name__=="__main__":
    record=(HERE/"冻结记录.md").read_text()
    files=[Path("config.json"),*Path.cwd().glob("*.py")]
    assert len(files)==7
    for file in files:
        assert f"|{file.name}|{hashlib.sha256(file.read_bytes()).hexdigest()}|" in record
    with patch.object(pd,"read_csv",guard.guarded_read),patch.object(main,"run_fold",job), \
         patch.object(main,"ProcessPoolExecutor",guard.GuardedPool), \
         patch.object(main,"observation_targets",guard.guarded_targets):
        frame,y,p=main.run_experiment(dev=False,workers=4)
    assert guard.reads==[5478,578] and len(guard.completed)==5
    assert frame.ID2.nunique()==76
    np.testing.assert_array_equal(p,np.mean(guard.completed,axis=0))
    np.testing.assert_array_equal(frame.index,guard.manifest.iloc[:,0])
    sse=np.sum((y-p)**2)
    sst=np.sum((y-y.mean())**2)
    print("PASS frozen",guard.reads,len(guard.completed),"R2",1-sse/sst,
          "SSE",sse,"SST",sst,"gap",sse-.2*sst,
          "twofold",np.sum((p/y>.5)&(p/y<2)),"MAPE",100*np.mean(abs(p/y-1)))
    patients,ix=np.unique(frame.ID2,return_inverse=True)
    def sums(data):
        return np.bincount(ix,weights=data)
    blocks=np.stack([sums(np.ones(len(y))),sums(y),sums(y*y),sums((y-p)**2),
                     sums((p/y>.5)&(p/y<2)),sums(abs(p/y-1))],axis=1)
    rng=np.random.default_rng(20261225)
    ids=rng.integers(len(patients),size=(5000,len(patients)))
    n,sy,sy2,ss,hit,err=blocks[ids].sum(axis=1).T
    assert np.all(sy2>sy*sy/n)
    summary=np.stack([1-ss/(sy2-sy*sy/n),100*hit/n,100*err/n],axis=1)
    print("Bootstrap percentiles",np.quantile(summary,[.025,.975],axis=0))
