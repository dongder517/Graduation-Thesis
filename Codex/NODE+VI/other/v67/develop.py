"""Run in a core directory. All fitting and diagnostics use development patients only."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path.cwd()), str(HERE.parent / "v51")]
import data_process as dp
import train
import predict
from development import load, splits, stats


def fold(job):
    i, raw, query, y, idx, seed = job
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
        model = train.fit_model(f, raw)
        assert seen[0] == set(raw.ID2)
        if len(seen) > 1:
            assert len(seen) == 4
            assert all(sum(k in s for s in seen[1:]) == 2 for k in seen[0])
        p = predict.predict_test(*model, g)
        assert p.shape == y.shape and np.isfinite(p).all() and (p > 0).all()
        if i < 5:
            times = np.array([0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 21,
                              21.001, 24, 30, 36, 42, 48, 60, 72, 84, 96, 120.])
            subjects = g.drop_duplicates("ID2").reset_index(drop=True)
            grid = subjects.loc[subjects.index.repeat(len(times))].reset_index(drop=True)
            grid["TAD"] = np.tile(times, len(subjects))
            grid["dose_time"] = grid.TAD + grid.duration_TOTAL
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
        print("fold", i, len(raw), len(y), *stats(y, p).round(6), flush=True)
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
    plans = splits(d)
    if repeats:
        for seed in range(43,47):
            plans.extend(GroupKFold(5, shuffle=True, random_state=seed).split(d,groups=d.ID2))
    jobs = [(i, d.iloc[a], d.iloc[b].drop(columns="MTX"), d.MTX.to_numpy()[b], b,
             42 + (i if i < 8 else (i-8)%5)) for i,(a,b) in enumerate(plans)]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(fold,jobs))
    report(d, results, repeats)
    print("PASS development", len(plans))


if __name__ == "__main__":
    run("--repeat" in sys.argv)
