"""v40 cwd. Change only the fixed model's early marginalization. Dev only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v38"))
from cohort import (data, np, pd, predict, patch, load_and_clean_data, ResidualCalibrator,
                    report, ProcessPoolExecutor)
import torch
from data_process import create_inputs,split_and_normalize
from model import DifferentiableTwoCompSolver


def correction(frame):
    _,_,clin,segs,index,tad=create_inputs(frame)
    cr,alb,age=clin.double().unbind(-1)
    params=clin.new_tensor([4.91,18.4,2.18,.063],dtype=torch.double).repeat(len(age),1)
    params[:,0]*=(cr/98)**.49*(alb/40)**.35*(.89**(age>60).double())
    solve=DifferentiableTwoCompSolver()
    def reference(delta):
        return solve(params.log()[:,None]+delta,segs.double(),index,tad.double())
    median=reference(0)
    out={}
    for kind,variance in [("CL",[.101974,0,0,0]),("CLV",[.101974,.037696,0,0]),
                          ("all",[.101974,.037696,.088392,.15258])]:
        dims=sum(v>0 for v in variance)
        shift=(torch.eye(4,dtype=torch.double)*torch.tensor(variance,dtype=torch.double).sqrt())[:dims]*dims**.5
        m=reference(torch.cat([shift,-shift]))
        out[kind,"mean"]=(m.mean(1)/median[:,0]).numpy()
        out[kind,"geo"]=((m.log().mean(1)-median[:,0].log()).exp()).numpy()
    return out


def fold(job):
    d,i=job
    tr,b,x,v,p,q=data(d,i)
    f,g=split_and_normalize(tr,d.iloc[b].drop(columns="MTX"))
    r=np.log(tr.MTX.to_numpy()/p)
    c=ResidualCalibrator().fit(x,r,tr.ID2,tr.group_id)
    with patch.object(predict,"residual_inputs",return_value=(v,q)):
        base=predict.predict_test(None,c,v)
    e=x.TAD.to_numpy()<=21
    h=v.TAD.to_numpy()<=21
    u,w=correction(f),correction(g)
    out={"v40":base}
    for key in u:
        for power in (.25,.5):
            l=p[e]*u[key][e]**power
            j=q[h]*w[key][h]**power
            z=x.loc[e].assign(log_pk=np.log(l))
            val=v.loc[h].assign(log_pk=np.log(j))
            target=np.log(tr.MTX.to_numpy()[e]/l).clip(-3,3)
            for m,wt in zip(c.models[:3],(None,c.weights(tr.ID2,.5)[e],c.weights(tr.ID2[e],.5))):
                m.fit(z,target,sample_weight=None if wt is None else wt/wt.mean())
            alt=base.copy()
            alt[h]=j*c.predict(val)
            out[key,power]=alt
            gate=np.clip((7-v.TAD.to_numpy())/3,0,1)
            out[key,power,"peak"]=base+gate*(alt-base)
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(fold,[(d,i) for i in range(5)]))
    report(d,scores)
