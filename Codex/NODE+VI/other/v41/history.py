"""Development-only historical baseline study. Run from v40 with v28 cache."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v38"))
from cohort import (data, np, pd, predict, patch, load_and_clean_data, ResidualCalibrator,
                    report, ProcessPoolExecutor)
from data_process import DATA


def history(d):
    frame=pd.read_csv(DATA/"甲氨蝶呤.csv",encoding="gb18030",low_memory=False,skiprows=range(1,5),
        usecols=["ID2","Date","Time","AMT","duration","Cr","CLCR","BUN","ALB","HCT","TP","BW"])
    frame=frame.loc[frame.AMT.notna()&frame.ID2.isin(d.ID2)].copy()
    frame["start"]=pd.to_datetime(frame.Date+" "+frame.Time,format="mixed")
    end=frame.start+pd.to_timedelta(frame.duration.astype(float),unit="h")
    gap=(frame.start-end.groupby(frame.ID2).shift()).dt.total_seconds()/3600
    frame["course"]=(gap.isna()|(gap>12)).groupby(frame.ID2).cumsum()
    keys=["ID2","course"]
    frame["dose"]=frame.groupby(keys).AMT.transform("sum")
    f=frame.drop_duplicates(keys).copy()
    days=f.groupby("ID2").start.diff().dt.total_seconds().div(86400)
    f["interval"]=days.fillna(0)
    for name in ("Cr","CLCR","BUN","ALB","HCT","TP","BW","dose"):
        val=np.log(f[name].clip(lower=.01))
        assert val.notna().all()
        group=val.groupby(f.ID2)
        mean=(group.cumsum()-val)/group.cumcount().clip(lower=1)
        f[name+"_change"]=np.where(f.course==1,0,val-mean)
    f["cr_min"]=f.Cr/f.Cr.groupby(f.ID2).cummin()
    f["dose_max"]=f.dose/f.dose.groupby(f.ID2).cummax()
    f["effort"]=f.groupby("ID2").dose.cumsum()-f.dose
    ref=f.set_index(keys).reindex(pd.MultiIndex.from_frame(d[keys]))
    np.testing.assert_allclose(d.AMT_TOTAL,ref.dose)
    np.testing.assert_allclose(d.Cr,ref.Cr)
    return ref.reset_index(drop=True)


def fold(job):
    d,i,hist=job
    tr,b,x,v,p,q=data(d,i)
    a=d.index.get_indexer(tr.index)
    y=tr.MTX.to_numpy()
    r=np.log(y/p)
    c=ResidualCalibrator().fit(x,r,tr.ID2,tr.group_id)
    with patch.object(predict,"residual_inputs",return_value=(v,q)):
        base=predict.predict_test(None,c,v)
    out={"v40":base}
    t=v.TAD.to_numpy()
    e=x.TAD.to_numpy()<=21
    h=t<=21
    f=c.weights(tr.ID2,.5)[e]
    k=c.weights(tr.ID2[e],.5)
    gate=np.clip((t-4)/3,0,1)*np.clip((20-t)/4,0,1)
    renal=["Cr_change","CLCR_change","BUN_change","cr_min"]
    dose=["dose_change","interval","effort","dose_max"]
    body=["ALB_change","TP_change","HCT_change","BW_change"]
    for names,cols in [("renal",renal),("dose",dose),("both",renal+dose),("all",renal+dose+body)]:
        z=x.assign(**{col:hist[col].to_numpy()[a] for col in cols})
        w=v.assign(**{col:hist[col].to_numpy()[b] for col in cols})
        models=c.models[:3]
        for m,weights in zip(models,[None,f,k]):
            m.fit(z.loc[e],r[e].clip(-3,3),sample_weight=None if weights is None else weights/weights.mean())
        candidate=base.copy()
        candidate[h]=q[h]*c.predict(w.loc[h])
        out[names,"all"]=candidate
        out[names,"half"]=(base+candidate)/2
        out[names,"mid"]=base+.5*gate*(candidate-base)
    g=np.clip((t-4)/3,0,1)
    first=out["renal","all"]
    second=out["dose","all"]
    out["split"]=first+g*(second-first)
    out["split_half"]=(out["split"]+base)/2
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    h=history(d)
    print("history count",len(h),sum(d.course>1),np.quantile(h.cr_min,[.25,.5,.75,.95]),np.quantile(h.dose_max,[.05,.25,.5]))
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i,h) for i in range(5)]))
    report(d,scores)
