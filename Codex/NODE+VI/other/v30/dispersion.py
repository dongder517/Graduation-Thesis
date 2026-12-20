"""Development-only sensitivity study. Run from v28. Regenerate cached bases in v25."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v29"))
from renal import (torch,create_inputs,DifferentiableTwoCompSolver,scale,read,load_and_clean_data,
                   split_and_normalize,summarize,ResidualCalibrator,np,ProcessPoolExecutor)


def deviation(frame,mode):
    _,_,clinical,segments,index,tad=create_inputs(frame)
    base=frame.drop_duplicates("group_id")
    clcr,alb,age=clinical.double().unbind(-1)
    if mode=="absolute":
        clcr=torch.tensor((base.eGFR1*base.BSA2/1.73).to_numpy(),dtype=torch.double)
    values=clinical.new_tensor([4.91,18.4,2.18,.063],dtype=torch.double).repeat(len(age),1)
    values[:,0]*=(clcr/98)**.49*(alb/40)**.35*(.89**(age>60).double())
    def curve(shift):
        par=values.log()[:,None]+shift
        return DifferentiableTwoCompSolver()(par,segments.double(),index,tad.double()).log()
    h=torch.eye(4,dtype=torch.double)*1.e-4
    slope=(curve(h)-curve(-h))/2.e-4
    var=slope.square() @ slope.new_tensor([.101974,.037696,.088392,.152580])
    return (var+.401**2).sqrt().numpy()


def fold(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr,va=split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    t=v.TAD.to_numpy()
    e=x.TAD.to_numpy()<=21
    h=t<=21
    late=np.exp(.1*np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)-.6*np.clip((t-84)/24,0,1))
    out={}
    for mode in ("raw","absolute"):
        z,u=scale(tr,x,p,mode,False)
        w,l=scale(va,v,q,mode,False)
        y=np.log(tr.MTX.to_numpy()/u)
        st,sv=deviation(tr,mode),deviation(va,mode)
        if mode=="raw" and i==0:
            for mi,ma in [(-1,3),(3,6),(6,15),(15,21)]:
                selected=(x.TAD.to_numpy()>mi)&(x.TAD.to_numpy()<=ma)
                print(mi,ma,selected.sum(),np.std(y[selected]),np.mean(st[selected]),np.std((y/st)[selected]))
        c=ResidualCalibrator().fit(z,y,tr.ID2,tr.group_id)
        base=l*c.predict(w)*late
        out["v29"]=out.get("v29",0)+base/2
        for kind,strength in [("power",.5),("power",1.),("floor",.65),("floor",.8),("floor",1.)]:
            a1 = st[e]**strength if kind=="power" else np.maximum(st[e],strength)
            b1 = sv[h]**strength if kind=="power" else np.maximum(sv[h],strength)
            for weight in ((False,True) if kind=="power" else (False,)):
                target=y[e].clip(-3,3)/a1
                mult=a1 if weight else np.ones_like(a1)
                for m,f in zip(c.models[:3],(np.ones(e.sum()),c.weights(tr.ID2,.5)[e],c.weights(tr.ID2[e],.5))):
                    g=mult*f
                    m.fit(z.loc[e],target,sample_weight=g/g.mean())
                m0,m1,m2=[np.exp(m.predict(w.loc[h])*b1+.15) for m in c.models[:3]]
                gate=np.clip((t[h]-4)/3,0,1)
                pred=base.copy()
                pred[h]=l[h]*((1-gate)*m0+gate*(m1+m2)/2)
                key=kind,strength,weight
                out[key]=out.get(key,0)+pred/2
                blend=np.clip((t-6)/2,0,1)
                out[key+("gate",)]=out.get(key+("gate",),0)+(base+blend*(pred-base))/2
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    summarize(scores,d)
