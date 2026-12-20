"""Retrospective scores only. Run at NODE+VI root, no writes or choice of predictors."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"v10"))
from ablation import compare, load_and_clean_data, observation_targets, paired
from evaluate import calculate_clinical_metrics


def decompose(data,y,original,comparison):
    gain=(comparison-y)**2-(original-y)**2
    _,codes=np.unique(data.ID2,return_inverse=True)
    cluster=np.bincount(codes,weights=gain)
    print("total SSE gain",gain.sum().round(3),"patients with positive gain",sum(cluster>1e-8),
          "of",len(cluster),"largest gain",cluster.max().round(3),"min after omitting one", (gain.sum()-cluster.max()).round(3))
    print("paired 95% interval",paired(y,original,comparison,data.ID2))
    for lo,hi in [(-1,6),(6,15),(15,21),(21,999)]:
        mask=(data.TAD.to_numpy()>lo)&(data.TAD.to_numpy()<=hi)
        a,b=original[mask]/y[mask],comparison[mask]/y[mask]
        print(lo,hi,"n",int(mask.sum()),"SSE gain",round(gain[mask].sum(),2),
              "2-fold delta count",int(((a>.5)&(a<2)).sum()-((b>.5)&(b<2)).sum()),
              "sum APE delta", round(np.sum(abs(a-1)-abs(b-1)),2))


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:
        res=list(pool.map(compare,range(5)))
    data,test=load_and_clean_data()
    dev,ext={},{}
    for key in res[0][1]:
        p=np.empty(len(data))
        for b,d,_ in res:
            p[b]=d[key]
        dev[key]=p
        print(key,round(calculate_clinical_metrics(data.MTX.to_numpy(),p)["R2"],6))
    for key in ("single12","zero24","v9"):
        print("development v8 minus",key)
        decompose(data,data.MTX.to_numpy(),dev["risk24"],dev[key])
    # Score only v7, v8, v9 frozen at their original parameters. No training after here.
    for key in res[0][2]:
        ext[key]=np.mean([item[2][key] for item in res],axis=0)
    target=observation_targets(test.index)
    for key,p in ext.items():
        print(key,calculate_clinical_metrics(target,p))
    for key in ("single12","v9"):
        print("retrospective v8 minus",key)
        decompose(test,target,ext["risk24"],ext[key])
