"""Run in a version's implementation directory. No patient information exported."""
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
import data_process as data

path = data.DATA / "甲氨蝶呤.csv"
raw = pd.read_csv(path, encoding="gb18030", skiprows=range(1,5), low_memory=False,
                  usecols=["ID", "ID2", "AMT", "TAD", "Date", "Time", "duration"])
manifest = pd.read_csv(data.DATA / "test_nn.csv", usecols=[0,3])
protected = raw.ID2.isin(manifest.ID2)
assert not set(raw.ID[protected]) & set(raw.ID[~protected])
positions = set(raw.index[~protected & raw.AMT.isna()] + 5)
original = pd.read_csv
requests = []


def checked(file, *args, **kwargs):
    cols = kwargs["usecols"]
    if file.name=="test_nn.csv":
        assert cols == [0, 3]
    else:
        assert "7-OH MTX" not in cols
        if "MTX" in cols:
            allowed = {j for j in range(1,len(raw)+5) if not kwargs["skiprows"](j)}
            assert allowed == positions
            requests.append(len(allowed))
    return original(file,*args,**kwargs)


with patch.object(pd,"read_csv",checked):
    dev,test = data.load_and_clean_data()
assert requests == [5478]
assert len(test)==578 and len(set(test.index))==578
assert set(test.index) == set(manifest.iloc[:,0])
assert not set(dev.ID2) & set(test.ID2)
assert np.array_equal(raw[raw.AMT.isna()].reset_index(drop=True).loc[test.index,"TAD"],test.TAD)
assert not set(test) & {"MTX","7-OH MTX"}
dose = raw[raw.AMT.notna()].copy()
dose["stamp"] = pd.to_datetime(dose.Date+" "+dose.Time,format="mixed")
dose["end"] = dose.stamp + pd.to_timedelta(dose.duration.astype(float), unit="h")
gap = dose.stamp.sub(dose.groupby("ID2").end.shift()).dt.total_seconds()/3600
g = (dose.ID2.ne(dose.ID2.shift())|gap.gt(12)).cumsum()
# 同一个 ID2 可有不同原始 ID，跨块时仍须构成两个独立疗程。
assert gap[dose.ID2.ne(dose.ID2.shift()) & gap.notna()].gt(12).all()
for f in [dev,test]:
    assert (f.start<=f.stamp).all()
    assert (f.stamp+pd.Timedelta(minutes=2)>=f.group_id.map(dose.groupby(g).end.max())).all()
    np.testing.assert_allclose(f.AMT_TOTAL, f.group_id.map(dose.groupby(g).AMT.sum()))
    assert (f.course==f.group_id.map(dose.groupby(g).ID2.first().groupby(dose.groupby(g).ID2.first()).cumcount()+1)).all()
    delta = (f.stamp-f.group_id.map(dose.groupby(g).end.max())).dt.total_seconds()/3600-f.TAD
    print(len(f), "timestamp discrepancies > 2 min", (delta.abs()>2/60).sum(),
          "max abs hours", round(delta.abs().max(),4))
print("PASS: exact CSV label rows, both patient keys, dose timing, TAD and test coverage")
