"""Conditional targets built entirely inside outer training groups. Run in v43."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v44"))
from cdf import (design,load_and_clean_data,ProcessPoolExecutor,report,np,pd)


def targets(x,residual,patients,courses):
    # Remove a broad time and regimen trend from both tasks before pooling.
    t=x.TAD.to_numpy()
    f=pd.DataFrame(dict(t=np.searchsorted([4,7,12,15,21,36,60,84],t),r=residual.clip(-3,3),
                        single=x.fraction.to_numpy()==1,person=np.asarray(patients),course=np.asarray(courses)))
    f["adj"]=f.r-f.groupby(["single","t"]).r.transform("median")
    early=t<=21
    index=f.loc[early]
    late=f.loc[~early].groupby("course").adj.mean()
    same=index.course.map(late)
    person=index.groupby("person").adj.transform("mean")
    previous=index.groupby("person").adj.transform("sum")-index.adj
    previous/=index.groupby("person").adj.transform("size")-1
    shrink=same.corr(index.adj)*index.adj.std()/same.std()
    stats=[same.notna().sum(),same.corr(index.adj),previous.corr(index.adj),shrink]
    shifts={"course":((same*shrink-index.adj).fillna(0)).to_numpy(),
            "patient":(person-index.adj).to_numpy()}
    return shifts,stats


def fold(job):
    tr,b,x,v,p,q,e,h,t,c,base,raw,u,l=design(job)
    out={"v43":base}
    r=np.log(tr.MTX.to_numpy()/p)
    shifts,stats=targets(x,r,tr.ID2,tr.group_id)
    print(job[1],np.round(stats,4))
    weights=[None,c.weights(tr.ID2,.5)[e],c.weights(tr.ID2[e],.5)]
    gate=np.clip((t-4)/3,0,1)
    for key,shift in shifts.items():
        for power in (.25,.5):
            y=(r[e].clip(-3,3)+power*shift).clip(-3,3)
            for m,w in zip(c.models[7:],weights):
                m.fit(u.drop(columns="alt").loc[e],y,sample_weight=None if w is None else w/w.mean())
            changed=q[h]*c.predict_peak(l.drop(columns="alt").loc[h],start=7)
            pred=base.copy()
            c0=c.predict(v.loc[h])
            initial=q[h]*c0
            peak=t[h]<7
            val=l.alt.to_numpy()[h][peak]
            initial[peak]+=np.clip((7-t[h][peak])/3,0,1)*(val*c.predict_peak(v.loc[h].loc[peak].assign(log_pk=np.log(val)))-initial[peak])
            pred[h]=initial+gate[h]*(changed-initial)
            out[key,power]=pred
            out[key,power,"blend"]=(pred+base)/2
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
