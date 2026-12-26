"""选择锁定后复核五折训练可复现性和分组敏感性，不重选。"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import pandas as pd
import torch
import main
import data_process as dp
from predict import WEIGHTS
from train import set_seed

def run(job):
    i,a,b=job
    frame = dp.read_table("tran_nn.csv")
    assert set(frame.patient).isdisjoint(dp._DATA["test_ranks"])
    orig = main.fit_base
    def fit(f,scaler):
        pd.testing.assert_frame_equal(f,frame.iloc[a],check_exact=True)
        assert scaler == dp.fit_scaler(f)
        return orig(f,scaler)
    with patch.object(pd,"read_csv",side_effect=AssertionError("read")),patch.object(main,"fit_base",fit):
        result = main.run_fold((i%5,frame.iloc[a],b,frame.iloc[b].drop(columns="MTX")))
    ids,values,saved=result
    if i<5:
        state,scaler=torch.load(WEIGHTS,weights_only=True)[i]
        assert scaler==saved[1]
        for k,v in state.items():
            torch.testing.assert_close(saved[0][k],v,rtol=0,atol=0)
    return ids,values


if __name__=="__main__":
    set_seed(42)
    frame=dp.read_table("tran_nn.csv")
    jobs=[]
    for s in (42,43,44):
        for a,b in main.splits(frame,s)[:5]:
            jobs.append((len(jobs),a,b))
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(run,jobs))
    for start in range(0,len(jobs),5):
        out=np.full(len(frame),np.nan)
        for ids,p in results[start:start+5]:
            assert np.isnan(out[ids]).all()
            out[ids]=p
        main.report("seed"+str(42+start//5),frame,out)
        k=(frame.TAD>6)&(frame.TAD<=15)
        main.report("window",frame[k],out[k])
    print("PASS OOF refit and state equality")
