"""How much does a correction rely on the mix of patients? Run from v59."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v59"))
from marginal import (read,rows,np,pd,load,gamma,gate,CORE,sets,stats,ProcessPoolExecutor,anchor,
                   ensembles,subsets,rank,density,mix,scale,HistGradientBoostingRegressor,
                   sample,safety,bound,spectral,properties,integrate)


def pieces(d,i,features):
    b,x,v,y,base,patient=rows(d,i)
    w=gate(v.TAD.to_numpy())*density(x,v,patient)
    prop=bound(x,v,y,base,sample(x,v,y,patient)*np.exp(.05))
    p=features.loc[x.index]
    q=features.loc[v.index]
    model=HistGradientBoostingRegressor(loss="gamma",max_iter=80,max_leaf_nodes=8,learning_rate=.06,
                        l2_regularization=8,random_state=42,early_stopping=False)
    model.fit(x[CORE],y/p.geom.to_numpy(),sample_weight=np.ones(len(y)))
    z=q.geom.to_numpy()*model.predict(v[CORE])
    return b,x,v,y,base,patient,p,q,w,prop,z


def worst(d,result):
    tab=safety(d,result)
    f,_,avg,_=ensembles(d,result)
    _,idx=np.unique(f.ID2,return_inverse=True)
    rnd=np.random.default_rng(42)
    samp=np.stack([rnd.choice(idx.max()+1,32,replace=False) for _ in range(5000)])
    y=f.MTX.to_numpy()
    b=avg["v49"]
    def aggregate(z):
        return np.bincount(idx,weights=z)[samp].sum(1)
    ratio=aggregate(y)/aggregate(b)
    groups=np.argsort(ratio).reshape(5,-1)
    print("breaks",np.quantile(ratio,[.2,.4,.6,.8]))
    gains={}
    for k,p in avg.items():
        r=100*(1-aggregate((y-p)**2)/aggregate((y-b)**2))
        gains[str(k)]=r[groups].mean(1)
    for ix in range(5):
        tab["q"+str(ix+1)]=tab.key.map({k:m[ix] for k,m in gains.items()})
    tab["least"]=tab.key.map({k:min(m) for k,m in gains.items()})
    return tab.sort_values(["ok","least","min_gain"],ascending=False)


def fold(job):
    b,x,v,y,base,patient,p,q,w,prop,z=pieces(*job)
    raw=(prop+z)/2
    out={"v49":base,"v59":base+w*(raw-base)}
    for name,tr,va in [("log_sd",p.sd,q.sd),("prior",x.log_pk,v.log_pk),
                       ("dose",scale(x,"ffm","volume"),scale(v,"ffm","volume")),
                       ("exposure",p.geom,q.geom),("total",p["mean"],q["mean"])]:
        for lo,hi in [(.1,.5),(.25,.75),(.5,.9)]:
            a,c=np.quantile(tr,[lo,hi])
            h=np.clip((np.asarray(va)-a)/(c-a),0,1)
            for side,r in [("low",1-h),("high",h)]:
                out[name,lo,side]=base+w*r*(raw-base)
    return b,out


if __name__=="__main__":
    d=load()
    f=d.loc[d.TAD.between(4,18)].drop(columns="MTX")
    a,g,s=integrate(f,15)
    features=pd.DataFrame(dict(geom=g,mean=a,sd=s),index=f.index)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i,features) for i in range(28)]))
    print(worst(d,result).round(5).to_string(index=False))
