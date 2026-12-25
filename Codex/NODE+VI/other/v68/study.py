"""Run in a core directory. All fitting and diagnostics use development patients only."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path.cwd()), str(HERE.parent / "v67")]
import data_process as dp
import train
import predict
from validation import load, splits, stats, report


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
        scaled = query.copy()
        doses = scaled.filter(regex="^AMT_").columns
        scaled[doses] = scaled[doses]*1.25
        test = dp.split_and_normalize(raw,scaled)[1]
        changed = predict.predict_test(*model,test)/(1.25*p)
        return idx, p, ratio, changed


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
            ids,p,_,_ = row
            assert np.array_equal(ids, plans[i][1])
            print("fold",i,*stats(d.MTX.to_numpy()[ids],p).round(6),flush=True)
            results.append(row)
    report(d, results, repeats)
    pos, p, ratio = [np.concatenate([r[j] for r in results[:5]]) for j in (0,1,3)]
    y = d.MTX.to_numpy()[pos]
    t = d.TAD.to_numpy()[pos]
    print("dose",np.quantile(abs(ratio-1),[.5,.95,1]))
    for l,h in [(-1,6),(6,15),(15,21),(21,84),(84,np.inf)]:
        k=(t>l)&(t<=h)
        r=p[k]/y[k]
        print("bin",h,k.sum(),"p/y",np.round(np.quantile(r,[.1,.5,.9]),5),"p-y",round(np.mean(p[k]-y[k]),6),
              "log_sd",round(np.log(r).std(),5),"over2",sum(r>=2),"under_half",sum(r<=.5))
    print("PASS development", len(plans))


if __name__ == "__main__":
    run("--repeat" in sys.argv)
