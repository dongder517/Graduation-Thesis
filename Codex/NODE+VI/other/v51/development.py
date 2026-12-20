"""From code/v49/代码实现49. Private development-only cache for the three ablations."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0,str(Path.cwd()))
import data_process as dp
import train
import predict
from model import ResidualCalibrator

HERE=Path(__file__).resolve().parent


def load():
    keys=pd.read_csv(dp.DATA/"test_nn.csv",usecols=[0,3])
    reader=pd.read_csv
    def guard(path,*args,**kw):
        if "MTX" in kw["usecols"]:
            selected=reader(dp.DATA/"甲氨蝶呤.csv",encoding="gb18030",skiprows=range(1,5),usecols=["ID2","AMT"])
            allowed=set(selected.index[selected.AMT.isna()&~selected.ID2.isin(keys.ID2)]+5)
            assert allowed=={j for j in range(5,len(selected)+5) if not kw["skiprows"](j)}
        assert "7-OH MTX" not in kw["usecols"]
        return reader(path,*args,**kw)
    with patch.object(pd,"read_csv",guard):
        d,_=dp.load_and_clean_data()
    assert set(d.ID2).isdisjoint(keys.ID2)
    return d


def splits(d):
    folds=list(GroupKFold(5,shuffle=True,random_state=42).split(d,groups=d.ID2))
    src=pd.read_csv(dp.DATA/"甲氨蝶呤.csv",encoding="gb18030",skiprows=range(1,5),
                    usecols=["ID2","AMT","Date","Time"],low_memory=False)
    f=src.loc[src.AMT.notna()&src.ID2.isin(d.ID2)]
    starts=pd.to_datetime(f.Date+" "+f.Time,format="mixed").groupby(f.ID2).min()
    first=d.ID2.map(starts)
    for year in (2019,2021,2023):
        left=pd.Timestamp(year,1,1)
        right=pd.Timestamp(year+2,1,1)
        a=np.flatnonzero(d.stamp<left)
        b=np.flatnonzero((first>=left)&(d.stamp>=left)&(d.stamp<right))
        assert d.iloc[a].stamp.max()<d.iloc[b].stamp.min()
        folds.append((a,b))
    for a,b in folds:
        assert set(d.iloc[a].ID2).isdisjoint(d.iloc[b].ID2)
    return folds


def save(job):
    d,i,a,b,directory,seed=job
    with patch.object(pd,"read_csv",side_effect=AssertionError("worker attempted file access")):
        tr=d.iloc[a]
        va=d.iloc[b].drop(columns="MTX")
        f,g=dp.split_and_normalize(tr,va)
        train.set_seed(seed)
        m=train.fit_base(f)
        x,p=train.crossfit_inputs(tr)
        v,q=predict.residual_inputs(m,g)
        assert not ({"MTX","7-OH MTX","ID2","group_id"} & set(x.columns))
        assert x.columns.equals(v.columns) and x.index.equals(tr.index) and v.index.equals(va.index)
        y=tr.MTX.to_numpy()
        c=ResidualCalibrator().fit(x,np.log(y/p),tr.ID2,tr.group_id,y)
        base=predict.predict_test(m,c,g)
        np.savez(directory/f"dev{i}.npz",a=a,b=b,x=x.to_numpy(),v=v.to_numpy(),cols=x.columns.to_numpy(str),
                 p=p,q=q,base=base)
        print("completed",i,len(tr),len(va),va.ID2.nunique(),((va.TAD>6)&(va.TAD<=15)).sum(),flush=True)


def data(d,i,directory=HERE):
    with np.load(directory/f"dev{i}.npz") as cache:
        a,b=cache["a"],cache["b"]
        tr=d.iloc[a]
        assert set(tr.ID2).isdisjoint(d.iloc[b].ID2)
        x=pd.DataFrame(cache["x"],columns=cache["cols"],index=tr.index)
        v=pd.DataFrame(cache["v"],columns=cache["cols"],index=d.index[b])
        np.testing.assert_allclose(x.TAD,tr.TAD)
        np.testing.assert_allclose(v.TAD,d.TAD.iloc[b])
        return tr,b,x,v,cache["p"],cache["q"],cache["base"]


def stats(y,p):
    f=p/y
    return np.array([r2_score(y,p),np.sqrt(np.mean((p-y)**2)),100*np.mean((f>.5)&(f<2)),100*np.mean(abs(f-1)),np.sum((p-y)**2)])


if __name__=="__main__":
    assert Path.cwd().name=="代码实现49"
    d=load()
    jobs=[(d,i,a,b,HERE,42+i) for i,(a,b) in enumerate(splits(d))]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(save,jobs))
