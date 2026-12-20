"""From v49. Score only development patients, never read external targets."""
from development import data, np, pd, load, stats, ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor

CORE=["TAD","dose_time","duration_TOTAL","AMT_TOTAL","fraction","dose_bsa","hour","rate",
      "CLCR","Cr","Age","Gender","BW","BSA2","ALB","BUN","eGFR1","HCT","log_pk","course",
      "dose_ratio","cr_ratio","interval","dose_change","dose_max","effort"]


def anchor(x,name):
    if name=="prior":
        return np.exp(x.log_pk.to_numpy())
    return x.AMT_TOTAL.to_numpy()/1000*np.exp(-(4.91/18.4)*(x.TAD.to_numpy()-10))


def gate(t):
    return np.clip(np.minimum(t-6.,15.-t),0,1)


def mid(d):
    return d.TAD.between(6,15,inclusive="right").to_numpy()


def fold(job):
    d,i=job
    tr,b,x,v,p,q,base=data(d,i)
    out={"v49":base}
    e=x.TAD.between(4,18).to_numpy()
    h=mid(v)
    t=v.TAD.to_numpy()[h]
    for kind in ["prior","dose"]:
        s=anchor(x.loc[e],kind)
        sv=anchor(v.loc[h],kind)
        for fields,cols in [("core",CORE),("all",list(x.drop(columns="alt")))]:
            for loss,power in [("gamma",0),("poisson",1)]:
                wt=s**power
                m=HistGradientBoostingRegressor(loss=loss,learning_rate=.06,max_iter=80,
                        max_leaf_nodes=8,l2_regularization=8,random_state=42,early_stopping=False)
                m.fit(x.loc[e,cols],tr.MTX.to_numpy()[e]/s,sample_weight=wt/wt.mean())
                other=sv*m.predict(v.loc[h,cols])
                for k in (.25,.5,.75):
                    pred=base.copy()
                    pred[h]+=k*gate(t)*(other-base[h])
                    out[kind,fields,loss,k]=pred
    return b,out


def arrays(d,results):
    version=list(results[0][1])
    for folds in (results[:5],results[5:]):
        ix=np.concatenate([b for b,_ in folds])
        assert len(np.unique(ix))==len(ix)
        val=d.iloc[ix]
        pred={name:np.concatenate([out[name] for _,out in folds]) for name in version}
        yield val,pred,folds


def report(d,results):
    for title,(f,pred,folds) in zip(("group","time"),arrays(d,results)):
        print(title,"R2 RMSE 2-Fold MAPE SSE | %gain vs v49 | worst %gain deleting one subject | folds improved")
        w=mid(f)
        y=f.MTX.to_numpy()[w]
        _,j=np.unique(f.ID2.to_numpy()[w],return_inverse=True)
        total=np.bincount(j,weights=(pred["v49"][w]-y)**2)
        for name,p in pred.items():
            np.testing.assert_array_equal(p[~w],pred["v49"][~w])
            loss=np.bincount(j,weights=(p[w]-y)**2)
            count=0
            for ix,out in folds:
                h=mid(d.iloc[ix])
                truth=d.MTX.to_numpy()[ix][h]
                count+=int(np.sum((out[name][h]-truth)**2)<np.sum((out["v49"][h]-truth)**2))
            print(name,*np.round(stats(y,p[w]),6),round(100*(1-loss.sum()/total.sum()),4),
                  round(100*np.min(1-(loss.sum()-loss)/(total.sum()-total)),4),count)


if __name__=="__main__":
    dev=load()
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(dev,i) for i in range(8)]))
    report(dev,result)
