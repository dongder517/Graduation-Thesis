"""Run in v43, dev-only. Compare paired aggregate effects from entire patients."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v44"))
from cdf import design,load_and_clean_data,ProcessPoolExecutor,report,np,pd


def fold(job):
    tr,b,x,v,p,q,e,h,t,c,base,raw,u,l=design(job)
    result={"old":raw,"v43":base}
    for cut in [36,48,60,72]:
        tail=np.clip((t-cut+6)/6,0,1)
        for part,gate in [("first",1-tail),("last",tail)]:
            result[cut,part]=raw*(base/raw)**gate
    return b,result


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
    raw=np.empty(len(d))
    base=raw.copy()
    for b,out in scores:
        raw[b],base[b]=out["old"],out["v43"]
    _,j=np.unique(d.ID2,return_inverse=True)
    y=d.MTX.to_numpy()
    t=d.TAD.to_numpy()
    rng=np.random.default_rng(42)
    for lo,hi in zip([21,36,48,60,72],[36,48,60,72,84]):
        mask=(t>lo)&(t<=hi)
        loss=lambda v:abs(v/y-1)
        hit=lambda v:((v/y>.5)&(v/y<2)).astype(int)
        change=np.bincount(j,weights=mask*(hit(base)-hit(raw)))
        ix=rng.integers(len(change),size=(5000,len(change)))
        print(lo,hi,mask.sum(),int(change.sum()),np.percentile(change[ix].sum(1),[5,95]),
              (loss(base)-loss(raw))[mask].mean(),(((base-y)**2-(raw-y)**2)[mask]).sum())
