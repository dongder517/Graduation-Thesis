"""Run in v52. Lower or higher density ablation on the paired update."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v52"))
from risk import (read, rows, np, pd, load, gamma, gate, CORE, sets, stats, ProcessPoolExecutor,
                  anchor, ensembles, subsets)
from consensus import rank
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from scipy.spatial.distance import cdist

PK=["CLCR","ALB","Cr","Age","BW","BSA2","TAD","duration_TOTAL","dose_bsa","fraction","log_pk"]


def distances(x,v,patient,cols,method):
    scaler=StandardScaler().fit(x[cols])
    z,w=scaler.transform(x[cols]),scaler.transform(v[cols])
    if method=="shrink":
        cov=LedoitWolf().fit(z).covariance_
        root=np.linalg.cholesky(cov)
        z,w=[np.linalg.solve(root,m.T).T for m in (z,w)]
    order=np.argsort(patient,kind="stable")
    _,starts=np.unique(patient[order],return_index=True)
    dist=cdist(np.vstack([z,w]),z[order])
    dist[:len(z)][patient[:,None]==patient[None,order]]=np.inf
    close=np.minimum.reduceat(dist,starts,axis=1)
    return np.partition(close,[4,19],axis=1)[:,[4,19]]


def fold(job):
    d,i=job
    b,x,v,y,base,patient=rows(d,i)
    step=np.median(np.stack([base,gamma(x,v,y),gamma(x,v,y,"prior")]),axis=0)-base
    g=gate(v.TAD.to_numpy())
    out={"v49":base,"v52":base+.5*g*step}
    for family,cols in [("pk",PK),("all",CORE)]:
        for method in ("plain","shrink"):
            values=distances(x,v,patient,cols,method)
            for k,z in zip([5,20],values.T):
                lo,hi=np.quantile(z[:len(x)],[.25,.90])
                a=np.clip((hi-z[len(x):])/(hi-lo),0,1)
                for direction,weight in [("dense",a),("sparse",1-a)]:
                    for scale in (.5,1.):
                        out[family,method,k,direction,scale]=base+scale*g*weight*step
    return b,out


if __name__=="__main__":
    d=load()
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(fold,[(d,i) for i in range(28)]))
    print(rank(d,result).round(6).to_string(index=False))
