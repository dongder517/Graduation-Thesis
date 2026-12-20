"""Compare time-dependent de-indexing without changing renal inputs to the learned ODE."""
from renal import *
from renal import scale


def compare(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr,va=split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    t=v.TAD.to_numpy()
    late=np.exp(.1*np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)-.6*np.clip((t-84)/24,0,1))
    out={}
    train=[scale(tr,x,p,k,False)[1] for k in ("raw","absolute")]
    query=[scale(va,v,q,k,False)[1] for k in ("raw","absolute")]
    for mode in ("half","kinetic","gate","window"):
        def blend(df,scales):
            t=df.TAD.to_numpy()
            weight={"half":.5,"kinetic":1-np.exp(-4.91*t/18.4),
                    "gate":np.clip((t-3)/2,0,1),"window":np.clip((t-3)/2,0,1)*np.clip((9-t)/3,0,1)}[mode]
            base,ref=scales
            r=base*(ref/base)**weight
            return df.assign(log_pk=np.log(r)),r
        z,u=blend(x,train)
        w,l=blend(v,query)
        c=ResidualCalibrator().fit(z,np.log(tr.MTX.to_numpy()/u),tr.ID2,tr.group_id)
        out[mode]=l*c.predict(w)*late
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(compare,[(d,i) for i in range(5)]))
    summarize(results,d)
