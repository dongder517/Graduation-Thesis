"""Study monotone means in the later early block. Run from v46, no test data."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v44"))
from cdf import design,load_and_clean_data,ProcessPoolExecutor,report,np,pd,predict,split_and_normalize
from data_process import create_inputs
from model import DifferentiableTwoCompSolver
from types import SimpleNamespace


def fold(job):
    d,i=job
    tr,b,x,v,p,q,e,h,t,c,base,raw,u,l=design(job)
    out={"v46":base}
    f,g=split_and_normalize(tr,d.iloc[b].drop(columns="MTX"))
    solver=SimpleNamespace(ode_solver=DifferentiableTwoCompSolver())
    m,n=[predict.typical_concentration(solver,create_inputs(z))[0] for z in (f,g)]
    weights=[None,c.weights(tr.ID2,.5)[e],c.weights(tr.ID2[e],.5)]
    gate=np.clip((t-4)/3,0,1)
    old=q[h]*c.predict_peak(l.drop(columns="alt").loc[h],start=7)
    for power in ["feature","both",-1.,-.5,.5,1.,2.]:
        def change(z,s,ref,use):
            z=z.drop(columns="alt").loc[use].copy()
            a=s[use]
            delta=np.log(a/ref[use])
            if power=="feature":
                z["delta"]=delta
            elif power=="both":
                z["typical"]=np.log(ref[use])
                z["neural"]=np.log(a)+delta
            else:
                a=a*np.cosh(power*delta)**(1/power)
                z["log_pk"]=np.log(a)
            return z,a
        z,s=change(u,p,m,e)
        w,a=change(l,q,n,h)
        r=np.log(tr.MTX.to_numpy()[e]/s)
        for model,wt in zip(c.models[7:],weights):
            model.fit(z,r.clip(-3,3),sample_weight=None if wt is None else wt/wt.mean())
        new=a*c.predict_peak(w,start=7)
        pred=base.copy()
        pred[h]+=gate[h]*(new-old)
        out[power]=pred
        out[power,"blend"]=(pred+base)/2
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
