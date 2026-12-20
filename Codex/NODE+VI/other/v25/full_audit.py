"""Run in v25. Exercise the full pipeline with physical CSV row and timing guards."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import os
import numpy as np
import pandas as pd
import data_process as dp
import main
import train as training
from unittest.mock import patch

reader=pd.read_csv
worker=main.run_fold
loader=main.observation_targets
parent=os.getpid()
completed=[]
reads=[]
raw=reader(dp.DATA/"甲氨蝶呤.csv",encoding="gb18030",skiprows=range(1,5),usecols=["ID2","AMT"])
manifest=reader(dp.DATA/"test_nn.csv",usecols=[0,3])
dev=set(raw.index[(~raw.ID2.isin(manifest.ID2)) & raw.AMT.isna()]+5)
test=set(np.flatnonzero(raw.AMT.isna())[manifest.iloc[:,0]]+5)
assert len(dev)==5478 and len(test)==578 and not dev & test


def guarded_read(path,*args,**kwargs):
    cols=kwargs["usecols"]
    assert "7-OH MTX" not in cols
    if path.name=="test_nn.csv":
        assert cols==[0,3]
    if "MTX" in cols:
        assert os.getpid()==parent and cols==["MTX"]
        rows={i for i in range(1,len(raw)+5) if not kwargs["skiprows"](i)}
        if reads==[]:
            assert rows==dev
        else:
            assert rows==test and reads==[5478] and len(completed)==5
        reads.append(len(rows))
    return reader(path,*args,**kwargs)


def guarded_job(job):
    i,data,a,b,external,_=job
    assert not set(external) & {"MTX","7-OH MTX"}
    assert not set(external.ID2) & set(data.ID2)
    assert not set(data.iloc[a].ID2) & set(data.iloc[b].ID2)
    seen = []
    members = []
    fit_base = training.fit_base
    inputs = training.residual_inputs
    def check_fit(f):
        assert set(f.ID2) <= set(data.iloc[a].ID2)
        assert not set(f.ID2) & set(data.iloc[b].ID2)
        assert not set(f.ID2) & set(external.ID2)
        members.append(set(f.ID2))
        return fit_base(f)
    def check_query(m, f):
        assert not set(f.ID2) & members[-1]
        assert "MTX" not in f
        features,p = inputs(m,f)
        np.testing.assert_allclose(features.log_pk,np.log(p))
        seen.extend(f.index)
        return features,p
    with patch.object(pd,"read_csv",side_effect=AssertionError("fold attempted CSV access")), \
         patch.object(training,"fit_base",check_fit), patch.object(training,"residual_inputs",check_query):
        result = worker(job)
    assert len(members)==4 and members[0]==set(data.iloc[a].ID2)
    assert sorted(seen)==sorted(data.iloc[a].index.tolist())
    return result


def guarded_targets(indices):
    assert np.array_equal(indices,manifest.iloc[:,0])
    assert len(completed)==5
    return loader(indices)


class GuardedPool(main.ProcessPoolExecutor):
    def map(self,fn,jobs,**kw):
        for result in super().map(fn,jobs,**kw):
            completed.append(result[2].copy())
            yield result


if __name__=="__main__":
    with patch.object(pd,"read_csv",guarded_read), patch.object(main,"run_fold",guarded_job), \
         patch.object(main,"ProcessPoolExecutor",GuardedPool), patch.object(main,"observation_targets",guarded_targets):
        frame,y,p=main.run_experiment(workers=4)
    assert reads==[5478,578]
    np.testing.assert_array_equal(p,np.mean(completed,axis=0))
    assert np.array_equal(frame.index,manifest.iloc[:,0])
    den=np.sum((y-y.mean())**2)
    sse=np.sum((y-p)**2)
    print("PASS full run", reads, len(completed), "R2",1-sse/den,
          "SSE",sse,"SST",den,"gap",sse-.2*den,
          "twofold",np.sum((p/y>.5)&(p/y<2)), "MAPE",100*np.mean(abs(p/y-1)))
