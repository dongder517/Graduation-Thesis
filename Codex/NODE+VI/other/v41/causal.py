"""Run from the v41 implementation. Challenge feature timing for first and later queries."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from unittest.mock import patch
import pandas as pd
import numpy as np
import data_process as dp


def guard(*args):
    raise AssertionError("label request")


def fake(indices):
    return np.zeros(len(indices))


if __name__=="__main__":
    for name in ("main.py","evaluate.py"):
        for version in range(25,int(Path.cwd().parent.name[1:])+1):
            f=Path.cwd().parents[1]/f"v{version}"/f"代码实现{version}"/name
            assert f.read_bytes()==Path(name).read_bytes()
    from history import history
    dev,_=dp.load_and_clean_data()
    ref=history(dev)
    for keys in dp._cfg["history"]:
        np.testing.assert_allclose(dev[keys].to_numpy(),ref[keys].to_numpy(),atol=1e-10)
    print("PASS independent baseline history")
    reader=pd.read_csv
    with patch.object(dp,"observation_targets",fake):
        _,original=dp.load_and_clean_data()
    for rank in (0,.5,1):
        selected=original.sort_values("stamp").groupby("ID2").apply(
            lambda frame: frame.index[int((len(frame)-1)*rank)],include_groups=False)
        stamp=original.loc[selected].set_index("ID2").stamp
        count=[]
        def change(path,*args,**kwargs):
            cols=kwargs["usecols"]
            if set(cols)&{"MTX","7-OH MTX"}:
                guard()
            frame=reader(path,*args,**kwargs)
            if "TAD" in cols:
                limit=frame.ID2.map(stamp)
                actual=pd.to_datetime(frame.Date+" "+frame.Time, format="mixed")
                future=frame.AMT.notna()&(actual>limit)
                frame.loc[future,"AMT"]*=2.
                frame.loc[future,dp.features+dp.labs]=777
                past=frame.AMT.isna()&(actual<limit)
                frame.loc[past,"TAD"]+=100.
                frame.loc[past,dp.features+dp.labs]=888
                count.extend([int(future.sum()),int(past.sum())])
            return frame
        with patch.object(pd,"read_csv",change),patch.object(dp,"observation_targets",fake):
            _,check=dp.load_and_clean_data()
        pd.testing.assert_frame_equal(original.loc[selected],check.loc[selected],check_dtype=False,check_exact=True)
        print("PASS",rank,len(selected),"future dose / earlier sampling rows perturbed",count)
