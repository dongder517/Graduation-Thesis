"""Test the mixture before ratio regression. Run from v58."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v58"))
from external import (read,rows,np,pd,load,gamma,gate,CORE,sets,stats,ProcessPoolExecutor,anchor,
                   ensembles,subsets,rank,density,mix,scale,HistGradientBoostingRegressor,
                   sample,safety,bound,spectral,properties)
from scipy.special import roots_hermitenorm


def integrate(f,n):
    grid,wt=roots_hermitenorm(n)
    wt/=wt.sum()
    chol=np.linalg.cholesky([[.20,.29],[.29,1.34]])
    m=np.zeros((3,len(f)))
    for i,g in enumerate(grid):
        for j,h in enumerate(grid):
            a,b=np.exp(chol@[g,h])
            p=draw(f,a,b)
            m+=wt[i]*wt[j]*np.stack([p,np.log(p),np.log(p)**2])
    return m[0],np.exp(m[1]),np.sqrt(np.maximum(0,m[2]-m[1]**2))


def draw(f,a,b):
    cl,v1,v2,v3,q2,q3=properties(f,"arshad")
    cl,v1=cl*a,v1*b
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
    d,i,features=job
    b,x,v,y,base,patient=rows(d,i)
    w=gate(v.TAD.to_numpy())*density(x,v,patient)
    prop=bound(x,v,y,base,sample(x,v,y,patient)*np.exp(.05))
    out={"v49":base}
    p=features.loc[x.index]
    q=features.loc[v.index]
    for k in ["fixed","arithmetic","geometric"]:
        for add in [False,True]:
            r=x[CORE]
            s=v[CORE]
            if add:
                r=r.assign(sd=p.sd)
                s=s.assign(sd=q.sd)
            model=HistGradientBoostingRegressor(loss="gamma",max_iter=80,max_leaf_nodes=8,learning_rate=.06,
                        l2_regularization=8,random_state=42,early_stopping=False)
            model.fit(r,y/p[k].to_numpy(),sample_weight=np.ones(len(y)))
            z=q[k].to_numpy()*model.predict(s)
            out["v58" if k=="fixed" and not add else (k,add)]=base+w*((prop+z)/2-base)
    return b,out


if __name__=="__main__":
    d=load()
    f=d.loc[d.TAD.between(4,18)].drop(columns="MTX")
    a,g,s=integrate(f,15)
    a25,g25,s25=integrate(f,25)
    for x,y in [(a,a25),(g,g25),(s,s25)]:
        print("check",np.quantile(abs(x/y-1),[.5,.95,1]))
    features=pd.DataFrame(dict(fixed=spectral(f,"arshad"),arithmetic=a,geometric=g,sd=s),index=f.index)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i,features) for i in range(28)]))
    print(safety(d,result).round(6).to_string(index=False))
