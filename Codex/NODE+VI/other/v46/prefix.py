"""Reconstruct each test query with only its prefix of infusion rows. Run in v43 onward."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import pandas as pd
from unittest.mock import patch
import data_process as dp


def check():
    with patch.object(dp,"observation_targets",side_effect=lambda ix:np.zeros(len(ix))):
        _,test=dp.load_and_clean_data()
    names=dp.features+dp.labs
    src=pd.read_csv(dp.DATA/"甲氨蝶呤.csv",encoding="gb18030",skiprows=range(1,5),
                    usecols=["ID2","AMT","Date","Time","duration"]+names,low_memory=False)
    src=src.loc[src.ID2.isin(test.ID2)&src.AMT.notna()].copy()
    src["start"]=pd.to_datetime(src.Date+" "+src.Time,format="mixed")
    src["duration"]=src.duration.astype(float)
    src["end"]=src.start+pd.to_timedelta(src.duration,unit="h")
    rounding=[]
    for _,query in test.iterrows():
        history=src.loc[(src.ID2==query.ID2)&(src.start<=query.stamp)]
        starts=history.start.diff().dt.total_seconds()/3600-history.duration.shift()
        number=(starts.isna()|(starts>12)).cumsum()
        last=history.loc[number==number.max()]
        row=last.iloc[0]
        np.testing.assert_allclose(query[names].to_numpy(float),row[names].to_numpy(float),equal_nan=True)
        elapsed=(query.stamp-last.end.max()).total_seconds()/3600
        rounding.append(elapsed)
        assert elapsed>=-2/60 and abs(elapsed-query.TAD)<=2/60
        for j,(_,item) in enumerate(last.iterrows()):
            lag=max((last.end.iloc[-1]-item.end).total_seconds()/3600,0)
            np.testing.assert_allclose([query[f"AMT_{j}"],query[f"duration_{j}"],query[f"lag_{j}"]],
                                       [item.AMT,item.duration,lag])
        amounts=history.groupby(number).AMT.sum()
        times=history.groupby(number).start.first()
        z=np.log(amounts)
        np.testing.assert_allclose([query.AMT_TOTAL,query.duration_TOTAL,query.course,query.dose_change,
             query.interval,query.effort,query.dose_max,query.cr_ratio,query.dose_ratio],
            [amounts.iloc[-1],last.duration.sum(),len(amounts),z.iloc[-1]-z.iloc[:-1].mean() if len(z)>1 else 0.,
             times.diff().dt.total_seconds().iloc[-1]/86400 if len(z)>1 else 0.,
             amounts.iloc[:-1].sum(),amounts.iloc[-1]/amounts.max(),row.Cr/history.Cr.iloc[0],
             amounts.iloc[-1]/amounts.iloc[0]],atol=1e-8)
    print("PASS reconstructed prefixes",len(test),"earliest hours",min(rounding),
          "before rounded end",sum(v<0 for v in rounding))


if __name__=="__main__":
    check()
