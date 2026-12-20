"""Ablate sets of baseline covariates and interactions. Run from v61."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v60"))
from strata import (np,pd,load,stats,ProcessPoolExecutor,ensembles,integrate,worst,pieces,CORE,
                    HistGradientBoostingRegressor)


def adjusted(base,w,prop,z):
    delta=(prop+z)/2-base
    return base+w*np.where(delta<0,.5*delta,delta)


def third(x,v,y,p,q):
    model=HistGradientBoostingRegressor(loss="gamma",max_iter=80,max_leaf_nodes=8,learning_rate=.06,
                        l2_regularization=8,random_state=42,early_stopping=False)
    model.fit(x,y/p.geom.to_numpy(),sample_weight=np.ones(len(y)))
    return q.geom.to_numpy()*model.predict(v)


def transform(f):
    r=f[CORE]
    g=f.eGFR1*f.BSA2/1.73
    renal=r.assign(gfr_abs=g,filter_ratio=g/f.CLCR,urea_ratio=f.BUN/f.Cr)
    plasma=r.assign(protein_share=f.ALB/f.TP,rbc_density=f.HGB/f.HCT,total_protein=f.TP,
                    erythrocytes=f.RBC)
    dose=r.assign(rel_exposure=f.dose_ratio*f.cr_ratio**.49,
                  dose_renal=f.AMT_TOTAL/f.CLCR,rate_renal=f.rate/f.CLCR,
                  past_dose=f.effort/np.maximum(f.course-1,1))
    age=r.assign(albumin_dose=f.dose_bsa/f.ALB,renal_t=f.TAD*(f.CLCR/98)**.49*(f.ALB/40)**.35*.89**(f.Age>60))
    return {"renal":renal,"plasma":plasma,"dose":dose,"pk":age,"all":f.drop(columns="alt")}


def fold(job):
    b,x,v,y,base,patient,p,q,w,prop,z=pieces(*job)
    out={"v49":base,"v61":adjusted(base,w,prop,z)}
    training=transform(x)
    held=transform(v)
    for k,m in training.items():
        assert np.isfinite(m).all().all() and np.isfinite(held[k]).all().all()
        new=third(m,held[k],y,p,q)
        for alpha in [.5,1.]:
            out[k,alpha]=adjusted(base,w,prop,(1-alpha)*z+alpha*new)
    return b,out


if __name__=="__main__":
    d=load()
    f=d.loc[d.TAD.between(4,18)].drop(columns="MTX")
    a,g,s=integrate(f,15)
    features=pd.DataFrame(dict(geom=g,mean=a,sd=s),index=f.index)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i,features) for i in range(28)]))
    print(worst(d,result).round(5).to_string(index=False))
    f,groups,avg,_=ensembles(d,result)
    for g in groups:
        print("single",*np.round(stats(f.MTX.to_numpy(),g["v61"])[[0,2,3]],6))
