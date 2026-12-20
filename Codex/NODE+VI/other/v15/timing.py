"""Run in the v15 implementation directory. Perturb later infusions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from unittest.mock import patch
import pandas as pd
import numpy as np
from data_process import load_and_clean_data, _cfg
dev, test = load_and_clean_data()
cols = [p + name for name in _cfg["changes"] for p in ["first_", "last_"]]
for f in (dev,test):
    assert (f.loc[f.course==1,cols+["days"]]==0).all().all()
    assert (f.loc[f.course>1,"days"]>0).all()
    assert np.isfinite(f[cols]).all().all()
read = pd.read_csv
for cutoff in ("2019-07-01","2021-11-01","2023-03-01"):
    def perturb(*args, **kwargs):
        df=read(*args, **kwargs)
        if "TAD" in df:
            mask=(pd.to_datetime(df.Date,format="mixed")>=cutoff)&df.AMT.notna()
            df.loc[mask,_cfg["changes"]]=1000
        return df
    with patch.object(pd, "read_csv",perturb):
        for a,b in zip((dev,test),load_and_clean_data()):
            past=a.stamp<cutoff
            pd.testing.assert_frame_equal(a.loc[past],b.loc[past],check_dtype=False)
            assert (a.loc[a.start>=cutoff,"Cr"]!=b.loc[a.start>=cutoff,"Cr"]).any()
print("PASS first course, interval, future infusion perturbations")
