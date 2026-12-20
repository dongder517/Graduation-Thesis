"""Run after ablation.py --dev-cache. Only development predictions are used."""
from ablation import ROOT, load_and_clean_data, split_and_normalize, ResidualCalibrator
from data_process import features, time_features, labs
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import r2_score


def design(f,p,mode):
    cols = (features + time_features + ["dose_time", "TAD"] + labs[:11]
            + ["dose_bsa", "fraction", "rate", "hour"] + labs[11:]
            + ["course", "dose_ratio", "cr_ratio"])
    x = f[cols].assign(log_pk=np.log(p))
    if "year" in mode:
        x["year"] = f.start.dt.year
    if "plan" in mode:
        x["tau"] = f.tau
        x["dose_bw"] = f.AMT_TOTAL / f.BW
        x["filtration"] = f.eGFR1 * f.BSA2 / 1.73
        x["load"] = f.AMT_TOTAL / x.filtration
    return x


def compare(i):
    d,_ = load_and_clean_data()
    c = np.load(ROOT/f"other/v10/dev{i}.npz")
    a,b = c["a"], c["b"]
    tr,va,_ = split_and_normalize(d.iloc[a],d.iloc[b],d.iloc[b])
    y = np.log(tr.MTX.to_numpy()/c["ptr"])
    out = {"v8":c["risk24"],"v9":c["v9"]}
    for mode in ("year","plan","year_plan"):
        x,q = [design(f,p,mode) for f,p in [(tr,c["ptr"]),(va,c["pva"])]]
        model = ResidualCalibrator().fit(x,y,tr.ID2,tr.group_id)
        out[mode] = c["pva"]*model.predict(q)
    return b,out


def report(y,t,p):
    r = p/y
    print(*(round(float(z),6) for z in [r2_score(y,p),np.mean((r>.5)&(r<2))*100,np.mean(abs(r-1))*100]+[
        r2_score(y[m],p[m]) for m in [(t>=3)&(t<=18),(t>6)&(t<=15)]]))


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(compare,range(5)))
    d,_ = load_and_clean_data()
    t,y = d.TAD.to_numpy(),d.MTX.to_numpy()
    for key in results[0][1]:
        p = np.empty(len(t))
        for b,v in results:
            p[b]=v[key]
        print(key)
        report(y,t,p)
        early = np.clip((t-6)/2,0,1)*np.clip((18-t)/3,0,1)
        late = np.clip((t-72)/24,0,1)
        report(y,t,p*np.exp(-.08*early-.6*late))
        middle = np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)
        for shift in (0,.05,.1):
            report(y,t,p*np.exp(-.08*early+shift*middle-.6*np.clip((t-84)/24,0,1)))
