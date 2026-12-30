"""固定 v153 的三期训练设计，不载入任何 MTX 列。只报告汇总。"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

o = Path(__file__).resolve().parent
d = o.parents[1]/"code/v153/代码实现153/data/full"
plan = pd.read_csv(o/"分折.csv", index_col="fold")
rows = []
for year in (2019, 2021, 2023):
    k = f"t{year}"
    path = d/(k+".fit.csv")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == plan.loc[k, "full_fit"]
    x = pd.read_csv(path, usecols=["patient","group_id","TAD","Age","Cr","CLCR","eGFR1","BW","H","Gender"])
    g = x.drop_duplicates("group_id")
    assert x.groupby("group_id").patient.nunique().eq(1).all()
    n = x.patient.nunique()
    courses = g.groupby("patient").size()
    a = x.groupby("patient").patient.transform("size").to_numpy()
    b = x.groupby("group_id").patient.transform("size").to_numpy()
    c = x.patient.map(courses).to_numpy()
    w, h = 1/(n*a), 1/(n*b*c)
    for u in [w,h]:
        np.testing.assert_allclose(pd.Series(u).groupby(x.patient).sum().to_numpy(),1/n)
    np.testing.assert_allclose(pd.Series(h).groupby(x.group_id).sum().to_numpy(),
        g.set_index("group_id").sort_index().patient.map(1/(n*courses)).to_numpy())
    diff = pd.Series(abs(w-h)).groupby(x.patient).sum()
    assert (diff>1.e-12).any()
    logage = np.log(g.Age/58.)
    assert np.isfinite(logage).all()
    assert (g[["Cr","CLCR","eGFR1","BW","H"]]>0).all().all()
    cor = np.log(g[["CLCR","eGFR1","Cr"]]).corr()
    row = dict(year=year,n=n,courses=len(g),obs=len(x),different=int((diff>1.e-12).sum()),
               total_variation=.5*diff.sum(),age_log_sd=logage.std(ddof=0),
               log_renal_r=cor.loc["CLCR","eGFR1"],log_cr_gfr_r=cor.loc["Cr","eGFR1"],
               log_cr_clcr_r=cor.loc["Cr","CLCR"])
    for window,mask in [("early",x.TAD<=6),("middle",(x.TAD>6)&(x.TAD<=15)),("late",x.TAD>15)]:
        row["n_"+window]=int(mask.sum())
        for approach,wt in [("C",w),("hierarchy",h)]:
            row[approach+"_"+window]=wt[mask].sum()
    rows.append(row)
pd.DataFrame(rows).to_csv(o/"训练设计复核.csv",index=False,mode="x",float_format="%.9g")
