"""Evaluate frozen development predictions across five partitions and over time."""
from repeat import read, sets, np, pd, load, stats, ProcessPoolExecutor, GroupKFold
from candidates import mid, anchor, gate, CORE
from sklearn.ensemble import HistGradientBoostingRegressor


def gather(d,results,ids):
    b=np.concatenate([results[i][0] for i in ids])
    assert len(b)==len(np.unique(b))
    order=np.argsort(b)
    out={k:np.concatenate([results[i][1][k] for i in ids])[order] for k in results[ids[0]][1]}
    for v in out.values():
        assert v.shape==b.shape and np.isfinite(v).all() and (v>0).all()
    return d.iloc[b[order]],out


def ensembles(d,results):
    groups=[]
    for ids in sets():
        f,out=gather(d,results,ids)
        assert f.index.equals(d.index[mid(d)])
        groups.append(out)
    avg={k:np.mean([row[k] for row in groups],axis=0) for k in groups[0]}
    return f,groups,avg,gather(d,results,[5,6,7])


def subsets(f,out):
    _,ix=np.unique(f.ID2,return_inverse=True)
    size=ix.max()+1
    rng=np.random.default_rng(42)
    sub=np.stack([rng.choice(size,32,replace=False) for _ in range(5000)])
    y=f.MTX.to_numpy()
    errors={name:np.bincount(ix,weights=(pred-y)**2)[sub].sum(1) for name,pred in out.items()}
    for name,err in errors.items():
        gain=(1-err/errors["v49"])*100
        yield name,np.array([np.mean(gain>0)*100,np.mean(gain),np.sort(gain)[:1000].mean(),np.percentile(gain,10)])


def summary(d,results):
    f,groups,avg,(future,ahead)=ensembles(d,results)
    r=dict(subsets(f,avg))
    print("average: R2, RMSE, hit, MAPE, SSE | forward R2 hit MAPE | subset win, mean, worst fifth, p10 | original R2 hit MAPE")
    for name,value in avg.items():
        aa=stats(f.MTX.to_numpy(),value)
        tt=stats(future.MTX.to_numpy(),ahead[name])
        oo=stats(f.MTX.to_numpy(),groups[0][name])
        print(name,*np.round(aa,6),"|",*np.round(tt[[0,2,3]],6),"|",*np.round(r[name],4),
              "|",*np.round(oo[[0,2,3]],6))


def rows(d,i):
    tr,b,x,v,p,q,base=read(d,i)
    e=x.TAD.between(4,18).to_numpy()
    h=mid(v)
    y=tr.MTX.to_numpy()[e]
    return b[h],x.loc[e],v.loc[h],y,base[h],tr.ID2.to_numpy()[e]


def gamma(x,v,y,kind="dose",cols=CORE):
    a=anchor(x,kind)
    model=HistGradientBoostingRegressor(loss="gamma",learning_rate=.06,max_iter=80,max_leaf_nodes=8,
            l2_regularization=8,random_state=42,early_stopping=False)
    model.fit(x[cols],y/a,sample_weight=np.ones(len(a)))
    return anchor(v,kind)*model.predict(v[cols])


def previous(job):
    d,i=job
    b,x,v,y,base,patient=rows(d,i)
    pred=base+.5*gate(v.TAD.to_numpy())*(gamma(x,v,y)-base)
    return b,{"v49":base,"v51":pred}


if __name__=="__main__":
    d=load()
    for k,indices in enumerate(sets()):
        for i,(a,b) in zip(indices,GroupKFold(5,shuffle=True,random_state=42+k).split(d,groups=d.ID2)):
            tr,z,*_=read(d,i)
            np.testing.assert_array_equal(b,z)
            assert d.index[a].equals(tr.index)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(previous,[(d,i) for i in range(28)]))
    summary(d,result)
    f,groups,avg,_=ensembles(d,result)
    for name in avg:
        values=np.stack([row[name] for row in groups])
        stat=np.stack([stats(f.MTX.to_numpy(),pred) for pred in values])
        print(name,"5 R2",stat[:,0],"mean SSE",stat[:,-1].mean(),"dispersion",
              values.var(0).sum(),"observation mean",avg[name].mean())
        np.testing.assert_allclose(stat[:,-1].mean(),values.var(0).sum()+np.sum((avg[name]-f.MTX)**2))
