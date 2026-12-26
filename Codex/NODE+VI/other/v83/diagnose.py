"""Recreate patient OOF diagnostics, without reading external outcomes."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load,splits,stats
from main import run_fold
from data_process import features

if __name__=="__main__":
    d=load()
    jobs=[(i,d.iloc[a],b,d.iloc[b].drop(columns="MTX"),None) for i,(a,b) in enumerate(splits(d)[:5])]
    out=np.empty(len(d))
    with ProcessPoolExecutor(4) as pool:
        for ids,p,_ in pool.map(run_fold,jobs):
            out[ids]=p
    f=d.assign(pred=out,logerr=np.log(out/d.MTX),sq=(out-d.MTX)**2,frac=d.AMT_0/d.AMT_TOTAL,
               dose_bsa=d.AMT_TOTAL/d.BSA2,rate=d.AMT_TOTAL/d.duration_TOTAL).sort_values("TAD")
    ratios=f.pred/f.groupby("group_id").pred.shift()
    print("SSE",f.sq.sum(),"pairs",ratios.count(),"over_tol",sum(ratios>1.000001),"max",ratios.max())
    for a,b in [(-1,6),(6,15),(21,84),(84,np.inf)]:
        g=f[(f.TAD>a)&(f.TAD<=b)]
        z=g[features+["TAD","AMT_TOTAL","duration_TOTAL","rate","dose_bsa","frac"]].corrwith(g.logerr,method="spearman")
        print("time",a,b,"top3 SSE share",g.groupby("ID2").sq.sum().nlargest(3).sum()/g.sq.sum())
        print(z.round(3).to_dict())
        for col in ["duration_TOTAL","AMT_TOTAL","frac","TAD"]:
            print(col,[(len(v),round(v.logerr.median(),3),round((v.pred-v.MTX).mean(),3)) for _,v in g.groupby(pd.qcut(g[col],4,duplicates="drop"),observed=True)])
