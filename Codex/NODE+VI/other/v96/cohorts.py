"""Measure patient-cohort support, without reading external outcomes."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
import numpy as np
import pandas as pd
from validation import load,splits
d=load()
for j,f in enumerate([d]+[d.iloc[a] for a,b in splits(d)]):
    dates=f.groupby('ID2').start.min()
    group=pd.qcut(dates,4,labels=False)
    assert group.nunique()==4
    print("partition",j,"n",len(f))
    for k,x in f.groupby(f.ID2.map(group)):
        if j==0:
            print(int(k),x.ID2.nunique(),len(x),sum(x.TAD<=6),sum((x.TAD>6)&(x.TAD<=15)),
                  round(x.MTX.std(ddof=0),4),round(x.duration_TOTAL.median(),3))
        assert x.ID2.nunique()>20 and np.isfinite(x.MTX.std()) and x.MTX.std()>0
print("PASS four nonempty cohorts")
