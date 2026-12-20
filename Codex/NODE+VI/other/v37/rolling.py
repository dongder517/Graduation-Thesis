"""Run in v35. Chronological cutoffs in development only. All prediction subjects enter after training stops."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v36"))
from cohorts import components, np, pd, r2_score, ProcessPoolExecutor, data_process


def score(y,p):
    r=p/y
    return [round(float(k),6) for k in (r2_score(y,p),100*((r>.5)&(r<2)).mean(),100*abs(r-1).mean())]


if __name__=="__main__":
    d,_=data_process.load_and_clean_data()
    cuts=[pd.Timestamp(f"{yr}-01-01") for yr in [2019,2021,2023,2025]]
    first=d.start.groupby(d.ID2).transform("min")
    jobs=[]
    for i,(left,right) in enumerate(zip(cuts,cuts[1:])):
        tr=np.flatnonzero(d.stamp<left)
        va=np.flatnonzero((first>=left)&(first<right)&(d.stamp>=left)&(d.stamp<right))
        assert not set(d.ID2.iloc[tr]) & set(d.ID2.iloc[va])
        print("window",left.year,len(tr),d.ID2.iloc[tr].nunique(),len(va),d.ID2.iloc[va].nunique(),
              (d.TAD.iloc[va]<=6).sum(),flush=True)
        jobs.append((i,d,tr,va))
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(components,jobs))
    y=d.MTX.to_numpy()
    b=np.concatenate([b for b,_ in results])
    assert np.unique(b).size==b.size
    for k in results[0][1]:
        if k=="v35":
            continue
        pred=np.concatenate([v[k] for _,v in results])
        print(k,score(y[b],pred),[round(r2_score(y[u],v[k]),6) for u,v in results])
