"""Run in v31 with development cache. Reuse earlier schedule diagnostics."""
from regimen import *


def base(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr,va=split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    t=v.TAD.to_numpy()
    z,u=build(tr,x,p)
    w,l=build(va,v,q)
    c=ResidualCalibrator().fit(z,np.log(tr.MTX.to_numpy()/u),tr.ID2,tr.group_id)
    pred=l*c.predict(w)*np.exp(.1*np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)-.6*np.clip((t-84)/24,0,1))
    return b,c.adjust_late(w,pred)


if __name__=="__main__":
    d,_=load_and_clean_data()
    t,y=d.TAD.to_numpy(),d.MTX.to_numpy()
    p=np.empty(len(y))
    with ProcessPoolExecutor(3) as pool:
        for b,r in pool.map(base,[(d,i) for i in range(5)]):
            p[b]=r
    g=np.clip((t-6)/2,0,1)*np.clip((18-t)/3,0,1)
    single=(d.fraction.to_numpy()==1)
    for h in (single,~single):
        m=h&(t>6)&(t<=15)
        print("squared multiplier",np.dot(y[m],p[m])/np.dot(p[m],p[m]))
    for mode,mask in [("all",1),("single",single),("multi",~single)]:
        for scale in (.5,1.,-0.5):
            print(mode,scale,end=" ")
            report(y,t,p*np.exp(-.15*scale*mask*g))
