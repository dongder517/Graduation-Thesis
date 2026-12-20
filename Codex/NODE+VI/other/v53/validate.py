"""Run from v53. Independently mask all training rows from the subject, then reduce by group."""
from support import rows, load, np, ProcessPoolExecutor, distances, PK, gate, gamma, ensembles, stats
from model import ResidualCalibrator


def verify(job):
    d,i=job
    b,x,v,y,base,patient=rows(d,i)
    c=ResidualCalibrator()
    c.fit_support(x,patient)
    dist=distances(x,v,patient,PK,"plain")[:,1]
    lo,hi=np.quantile(dist[:len(x)],[.25,.90])
    np.testing.assert_allclose([lo,hi],[c.lo,c.hi])
    z=c.scaler.transform(v[PK])
    r=c.radius(z)
    np.testing.assert_allclose(r,dist[len(x):])
    a=np.clip((hi-r)/(hi-lo),0,1)
    adj=np.median(np.stack([base,gamma(x,v,y),gamma(x,v,y,"prior")]),axis=0)-base
    p=base+gate(v.TAD.to_numpy())*a*adj
    return b,{"v49":base,"v53":p,"weight":a}


if __name__=="__main__":
    d=load()
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(verify,[(d,i) for i in range(28)]))
    for k in (list(range(5)),list(range(5,8))):
        weights=np.concatenate([result[i][1].pop("weight") for i in k])
        print("mean/zero/full",weights.mean(),sum(weights==0),sum(weights==1))
    for i in range(8,28):
        result[i][1].pop("weight")
    f,_,avg,(future,ahead)=ensembles(d,result)
    for frame,out in [(f,avg),(future,ahead)]:
        print("PASS",stats(frame.MTX.to_numpy(),out["v53"]))
