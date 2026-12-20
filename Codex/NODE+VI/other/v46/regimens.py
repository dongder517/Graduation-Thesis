"""Regimen descriptors from the dosing event stream alone. Run in v43."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v44"))
from cdf import design,load_and_clean_data,ProcessPoolExecutor,report,np,pd
from data_process import DATA


def descriptors(d):
    f=pd.read_csv(DATA/"甲氨蝶呤.csv",encoding="gb18030",skiprows=range(1,5),
                 usecols=["ID2","Date","Time","duration","AMT","RATE"],low_memory=False)
    f=f.loc[f.AMT.notna()&f.ID2.isin(d.ID2)].copy()
    f["duration"]=f.duration.astype(float)
    print("max rate reconstruction difference",abs(f.AMT/f.RATE-f.duration).max())
    f["start"]=pd.to_datetime(f.Date+" "+f.Time,format="mixed")
    f["end"]=f.start+pd.to_timedelta(f.duration,unit="h")
    gap=(f.start-f.groupby("ID2").end.shift()).dt.total_seconds()/3600
    f["course"]=(gap.isna()|(gap>12)).groupby(f.ID2).cumsum()
    key=["ID2","course"]
    groups=f.groupby(key)
    f["total"]=groups.AMT.transform("sum")
    f["length"]=groups.duration.transform("sum")
    f["speed"]=f.total/f.length
    f["last"]=groups.end.transform("last")
    f["first"]=groups.start.transform("first")
    f["breaks"]=(f["last"]-f["first"]).dt.total_seconds()/3600-f.length
    f["front"]=f.AMT/f.duration/f.speed
    lag=((f["last"]-f.end).dt.total_seconds()/3600).clip(lower=0)
    f["moment"]=(lag+f.duration/2)*f.AMT/f.total
    f["spread"]=((lag+f.duration/2)**2+f.duration**2/12)*f.AMT/f.total
    f["moment"]=groups.moment.transform("sum")
    f["spread"]=np.sqrt((groups.spread.transform("sum")-f.moment**2).clip(lower=0))
    g=f.drop_duplicates(key).copy()
    for name in ["length","speed","front"]:
        z=np.log(g[name])
        by=z.groupby(g.ID2)
        g[name+"_rel"]=z-by.transform("first")
        g[name+"_last"]=by.diff().fillna(0)
    table=g.set_index(key).reindex(pd.MultiIndex.from_frame(d[key])).reset_index(drop=True)
    np.testing.assert_allclose(table.total,d.AMT_TOTAL)
    np.testing.assert_allclose(table.length,d.duration_TOTAL)
    return table


def fold(job):
    d,i,tab=job
    tr,b,x,v,p,q,e,h,t,c,base,raw,u,l=design((d,i))
    out={"v43":base}
    a=d.index.get_indexer(tr.index)
    r=np.log(tr.MTX.to_numpy()/p)
    weights=[None,c.weights(tr.ID2,.5)[e],c.weights(tr.ID2[e],.5)]
    gate=np.clip((t-4)/3,0,1)
    old=q[h]*c.predict_peak(l.drop(columns="alt").loc[h],start=7)
    for cols in (["breaks","front","moment","spread"],["speed_rel","length_rel"],
                 ["speed_last","length_last"],["speed_rel","speed_last","length_rel","length_last","front_last"]):
        z=u.drop(columns="alt").assign(**{k:tab[k].to_numpy()[a] for k in cols})
        w=l.drop(columns="alt").assign(**{k:tab[k].to_numpy()[b] for k in cols})
        for m,wt in zip(c.models[7:],weights):
            m.fit(z.loc[e],r[e].clip(-3,3),sample_weight=None if wt is None else wt/wt.mean())
        new=q[h]*c.predict_peak(w.loc[h],start=7)
        pred=base.copy()
        pred[h]+=gate[h]*(new-old)
        out[cols[0],len(cols)]=pred
        out[cols[0],len(cols),"blend"]=(pred+base)/2
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    tab=descriptors(d)
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i,tab) for i in range(5)]))
    report(d,scores)
