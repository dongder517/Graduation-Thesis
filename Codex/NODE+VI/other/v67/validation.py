"""Run in a core directory. All fitting and diagnostics use development patients only."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
import data_process as dp
import train
import predict
from sklearn.metrics import r2_score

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


def stats(y,p):
    f=p/y
    return np.array([r2_score(y,p),np.sqrt(np.mean((p-y)**2)),100*np.mean((f>.5)&(f<2)),100*np.mean(abs(f-1)),np.sum((p-y)**2)])





def fold(job):
    i, raw, query, idx, seed = job
    assert set(raw.ID2).isdisjoint(query.ID2)
    assert not {"MTX", "7-OH MTX"}.intersection(query)
    original = train.fit_base
    seen = []
    def fit(f):
        assert set(f.ID2) <= set(raw.ID2)
        seen.append(set(f.ID2))
        return original(f)
    with patch.object(pd, "read_csv", side_effect=AssertionError("fold read file")), \
            patch.object(train, "fit_base", fit):
        train.set_seed(seed)
        f, g = dp.split_and_normalize(raw, query)
        model = (train.fit_base(f),)
        assert seen[0] == set(raw.ID2)
        assert len(seen) == 1
        p = predict.predict_test(*model, g)
        assert p.shape == (len(g),) and np.isfinite(p).all() and (p > 0).all()
        if i < 5:
            times = np.array([0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 21,
                              21.001, 24, 30, 36, 42, 48, 60, 72, 84, 96, 120.])
            subjects = g.drop_duplicates("ID2").reset_index(drop=True)
            grid = subjects.loc[subjects.index.repeat(len(times))].reset_index(drop=True)
            grid["TAD"] = np.tile(times, len(subjects))
            z = predict.predict_test(*model, grid).reshape(-1, len(times))
            assert np.isfinite(z).all() and (z > 0).all()
            ratio = z[:, 1:] / z[:, :-1]
            assert np.allclose(p[:4], predict.predict_test(*model, g.iloc[:4]), rtol=2e-5, atol=1e-9)
            for name in ["MTX", "7-OH MTX"]:
                try:
                    predict.predict_test(*model, g.iloc[:1].assign(**{name: 0}))
                except ValueError:
                    pass
                else:
                    raise AssertionError("target column accepted")
        else:
            ratio = None
        return idx, p, ratio


def metric(label, f, p):
    y = f.MTX.to_numpy()
    s = stats(y, p)
    patients, ix = np.unique(f.ID2, return_inverse=True)
    raw = np.bincount(ix, weights=(y-p)**2)
    patient_rmse = np.sqrt(np.mean(raw / np.bincount(ix)))
    print(label, len(f), len(patients), *s.round(7), round(patient_rmse, 6), flush=True)
    return s


def report(d, results, repeats=False):
    def gather(sl):
        ids = np.concatenate([r[0] for r in sl])
        assert len(ids) == len(set(ids))
        order = np.argsort(ids)
        p = np.concatenate([r[1] for r in sl])[order]
        return d.iloc[ids[order]], p
    for name, sl in [("oof",results[:5]), ("time",results[5:8])]:
        f,p = gather(sl)
        metric(name, f, p)
        for l,h in [(-1,6),(6,9),(9,12),(12,15),(6,15),(15,21),(21,84),(84,np.inf),(6,np.inf)]:
            k = (f.TAD > l) & (f.TAD <= h)
            if k.sum() > 1:
                metric(f"{name}.{l}-{h}", f.loc[k], p[k])
        if name == "oof":
            assert f.index.equals(d.index)
            ratio = np.concatenate([r[2] for r in sl])
            pos = ratio > 1+1e-6
            print("shape", len(ratio), pos.any(1).sum(), pos.sum(), (ratio > 1.1).any(1).sum(),
                  "boundary", np.quantile(ratio[:,15], [.05,.5,.95]).round(5),
                  "middle", pos[:,4:13].any(1).sum(), "max", ratio.max())
            pairs = f.assign(pred=p).sort_values("TAD").groupby("group_id")
            print("observed pairs", (pairs.MTX.diff()>0).sum(), (pairs.pred.diff()>0).sum(),
                  pairs.MTX.diff().notna().sum())
    if repeats:
        ps = [gather(results[:5])[1]]+[gather(results[j:j+5])[1] for j in range(8,28,5)]
        k = (d.TAD > 6) & (d.TAD <= 15)
        metric("repeat", d.loc[k], np.mean(ps,axis=0)[k])


def run(repeats=False):
    d = load()
    assert len(d) == 5478 and d.ID2.nunique() == 675
    original = pd.read_csv
    def check(path,*a,**kw):
        assert not {"MTX","7-OH MTX"}.intersection(kw["usecols"])
        return original(path,*a,**kw)
    with patch.object(pd,"read_csv",check):
        plans = splits(d)
    if repeats:
        for seed in range(43,47):
            plans.extend(GroupKFold(5, shuffle=True, random_state=seed).split(d,groups=d.ID2))
    jobs = [(i, d.iloc[a], d.iloc[b].drop(columns="MTX"), b,
             42 + (i if i < 8 else (i-8)%5)) for i,(a,b) in enumerate(plans)]
    with ProcessPoolExecutor(4) as pool:
        results = []
        for i, row in enumerate(pool.map(fold,jobs)):
            ids,p,_ = row
            assert np.array_equal(ids, plans[i][1])
            print("fold",i,*stats(d.MTX.to_numpy()[ids],p).round(6),flush=True)
            results.append(row)
    report(d, results, repeats)
    print("PASS development", len(plans))


if __name__ == "__main__":
    run("--repeat" in sys.argv)
