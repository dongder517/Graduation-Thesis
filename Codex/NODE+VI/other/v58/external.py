"""Fixed population predictions for development folds. Run from v57."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v57"))
from shift import (read,rows,np,pd,load,gamma,gate,CORE,sets,stats,ProcessPoolExecutor,anchor,
                   ensembles,subsets,rank,density,mix,scale,HistGradientBoostingRegressor,
                   sample,safety,bound)


def properties(f,name):
    if name=="arshad":
        bsa=.007184*f.H**.725*f.BW**.425
        cl=4.52*(f.Cr/(88.4*.74))**(-.49)*(f.Age/58)**(-.18)*(bsa/1.73)**.23*(1-.16*(f.Gender==2))
        params=[4.29,2.51,2.36,.37,.02]
    else:
        r=f.BSA2/1.97
        cl=9.41*r**.61*(f.Cr/68.08)**(-.56)*np.exp(.01*(f.Gender==2))
        params=[v*r.to_numpy() for v in [30.67,5.62,10.6,.87,.14]]
    return cl.to_numpy(),*params


def spectral(f,name):
    cl,v1,v2,v3,q2,q3=properties(f,name)
    h=np.zeros((len(f),3,3))
    h[:,0,0]=(cl+q2+q3)/v1
    for j,v,q in [(1,v2,q2),(2,v3,q3)]:
        h[:,j,j]=q/v
        h[:,j,0]=h[:,0,j]=-q/np.sqrt(v1*v)
    rate,u=np.linalg.eigh(h)
    out=np.zeros_like(rate)
    for col in f.filter(regex="^AMT_[0-9]+$"):
        suffix=col[3:]
        x=rate*f["duration"+suffix].to_numpy()[:,None]
        t=(f.TAD+f["lag"+suffix]).to_numpy()[:,None]
        factor=-np.expm1(-x)/np.where(x>0,x,1)
        out+=f[col].to_numpy()[:,None]*factor*np.exp(-t*rate)
    return np.sum(u[:,0,:]**2*out,axis=1)/v1


def fold(job):
    d,i=job
    b,x,v,y,base,patient=rows(d,i)
    w=gate(v.TAD.to_numpy())*density(x,v,patient)
    raw=sample(x,v,y,patient)*np.exp(.05)
    prop=bound(x,v,y,base,raw)
    out={"v49":base,"v57":base+w*(prop-base)}
    for name in ["arshad","blackman"]:
        p=spectral(d.loc[x.index].drop(columns="MTX"),name)
        q=spectral(d.loc[v.index].drop(columns="MTX"),name)
        assert np.all(p>0) and np.all(q>0)
        for how in ("level","tree","slopes"):
            if how=="level":
                z=q*np.mean(y/p)
            elif how=="slopes":
                r=np.stack([np.ones(len(p)),np.log(p),x.TAD],1)
                beta=np.linalg.lstsq(r,np.log(y),rcond=None)[0]
                error=np.log(y)-r@beta
                z=np.exp(beta[0]+beta[1]*np.log(q)+beta[2]*v.TAD.to_numpy())*np.mean(np.exp(error))
            else:
                model=HistGradientBoostingRegressor(loss="gamma",max_iter=80,max_leaf_nodes=8,
                        learning_rate=.06,l2_regularization=8,random_state=42,early_stopping=False)
                model.fit(x[CORE],y/p,sample_weight=np.ones(len(p)))
                z=q*model.predict(v[CORE])
            out[name,how,"agree"]=mix(base,prop,z,w)
            for k in (.25,.5):
                out[name,how,k]=base+w*((1-k)*prop+k*z-base)
    return b,out


if __name__=="__main__":
    d=load()
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i) for i in range(28)]))
    print(safety(d,result).round(6).to_string(index=False))
