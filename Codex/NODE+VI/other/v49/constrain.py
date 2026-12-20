"""Run from v48 using the dev cache. Check a return to the v28 later predictions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v44"))
from cdf import design,load_and_clean_data,ProcessPoolExecutor,report,np,pd


def fold(job):
    tr,b,x,v,p,q,e,h,t,c,base,raw,u,l=design(job)
    out={"v48":base}
    old=q[h]*c.predict_peak(l.drop(columns="alt").loc[h],start=7)
    # Calculate v43's simpler dose component explicitly using the fitted trees.
    ratio=[np.exp(m.predict(l.drop(columns="alt").loc[h])+.15) for m in c.models[7:10]]
    g=np.clip((t[h]-4)/3,0,1)
    simple=q[h]*((1-g)*ratio[0]+g*(ratio[1]+ratio[2])/2)
    raw[h]+=g*(simple-old)
    tail=t>84
    a=c.tail_action(t[tail])
    w=np.minimum(1.,(t[tail]-84)/6)
    d=np.log(a/raw[tail])/(1-.5*w)
    raw[tail]*=np.exp(-.5*w*d)
    out["simple"]=raw
    for boundary in (1.,2.,4.):
        shift=np.sign(d)*np.maximum(abs(d)-np.log(boundary),0)
        for power in (.25,.5):
            pred=raw.copy()
            pred[tail]*=np.exp(power*w*shift)
            out[boundary,power]=pred
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
