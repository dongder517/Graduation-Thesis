"""Audit body surface area and temporal case mix on development exposures only."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load, splits
from data_process import DATA
d=load()
r=pd.read_csv(DATA/"甲氨蝶呤.csv",encoding="gb18030",skiprows=range(1,5),usecols=["ID2","AMT","H","BW","BSA2"],low_memory=False)
r=r.loc[r.AMT.notna()&r.ID2.isin(d.ID2)]
for name,x in [("Mosteller",(r.H*r.BW/3600)**.5),("Du Bois",.007184*r.H**.725*r.BW**.425),("Stevenson",.0061*r.H+.0128*r.BW-.1529)]:
    print(name,len(x),np.quantile(abs(x-r.BSA2),[.5,.95,1]))
for j,(_,b) in enumerate(splits(d)[5:]):
    f=d.iloc[b]
    for a,h in [(-1,6),(6,15)]:
        x=f[(f.TAD>a)&(f.TAD<=h)]
        print(j,a,h,len(x),x.ID2.nunique(),x[["BSA2","CLCR","AMT_TOTAL","duration_TOTAL","TAD","MTX"]].median().values)
c=d.drop_duplicates("group_id")
print("n",len(c),"range",c.BSA2.min(),c.BSA2.max(),"correlations",c[["BW","AMT_TOTAL","CLCR"]].corrwith(c.BSA2).values)
