"""Run from v50 after development.py. Rebuild V50 inside the same patient folds."""
from development import np, pd, data, load, stats, ResidualCalibrator, predict, patch, ProcessPoolExecutor


def fold(job):
    d,i=job
    tr,b,x,v,p,q,base=data(d,i)
    if i>=5:
        return b,base,None,None
    y=tr.MTX.to_numpy()
    c=ResidualCalibrator().fit(x,np.log(y/p),tr.ID2,tr.group_id,y)
    with patch.object(predict,"residual_inputs",return_value=(v,q)):
        candidate=predict.predict_test(None,c,v)
    t=v.TAD.to_numpy()
    np.testing.assert_array_equal(base[t>=7],candidate[t>=7])
    return b,base,candidate,q


def describe(frame):
    y=frame.MTX.to_numpy()
    p=frame.pred.to_numpy()
    print("obs pts R2 RMSE hit% MAPE SSE",len(y),frame.ID2.nunique(),np.round(stats(y,p),6),
          "mean y, p, SSE optimal global multiplier",np.round([y.mean(),p.mean(),p@y/(p@p)],4))


if __name__=="__main__":
    d=load()
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(fold,[(d,i) for i in range(8)]))
    for i,group in enumerate((results[:5],results[5:])):
        frame=d.iloc[np.concatenate([b for b,*_ in group])].copy()
        frame["pred"]=np.concatenate([a for _,a,_,_ in group])
        assert frame.index.is_unique
        mid=frame.TAD.between(6,15,inclusive="right")
        print("scope",i)
        describe(frame)
        describe(frame.loc[mid])
        if not i:
            for name,pos in [("v50",2),("uncalibrated",3)]:
                z=frame.assign(pred=np.concatenate([r[pos] for r in group]))
                print(name)
                describe(z)
                describe(z.loc[mid])
            print("v50 potentially changed",sum(frame.TAD<7),"in 6-7h",sum(mid&(frame.TAD<7)))
        w=frame.loc[mid]
        for keys in [pd.cut(w.TAD,[6,9,12,15]), w.fraction.eq(1), w.course.eq(1),
                     pd.cut(w.start.dt.year,[2015,2018,2020,2022,2024]),pd.cut(w.pred,[0,10,20,40,1e6])]:
            for k,block in w.groupby(keys,observed=True):
                print(k,end=" ")
                describe(block)
        losses=(w.MTX-w.pred)**2
        patient=losses.groupby(w.ID2).sum().sort_values(ascending=False)
        print("top 1,5,10 share",np.round([patient[:n].sum()/losses.sum() for n in (1,5,10)],5))
        for b,p,*_ in group:
            f=d.iloc[b].assign(pred=p)
            describe(f.loc[f.TAD.between(6,15,inclusive="right")])
