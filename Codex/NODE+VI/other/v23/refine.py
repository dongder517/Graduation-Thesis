"""Run from v22. Vary only the number of local variational steps, before joint fitting."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from main import SEED, load_and_clean_data, GroupKFold, report, split_and_normalize, _cfg
from train import (combine_effects, reconstruction, kl_divergence_standard_normal, reparameterize,
                   set_seed, train_phase1, create_dataset_tensors, prior_samples, calibrate)
from model import ResidualCalibrator
from predict import predict_test,residual_inputs
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.metrics import r2_score


def pilot(job):
    steps,(i,d,a,b)=job
    set_seed(SEED+i)
    tr,va,_=split_and_normalize(d.iloc[a],d.iloc[b],d.iloc[b])
    x,y=create_dataset_tensors(tr)
    m=train_phase1((x,y))
    index=torch.tensor(pd.factorize(tr.drop_duplicates("group_id").ID2)[0])
    p=[torch.nn.Parameter(torch.zeros(int(index.max())+1,4)) for _ in range(2)]
    o=[torch.nn.Parameter(torch.zeros(len(index),1)) for _ in range(2)]

    def variational():
        z=combine_effects(reparameterize(*p,4),reparameterize(*o,4),index)
        kl=sum(kl_divergence_standard_normal(*q).sum() for q in (p,o))
        return (reconstruction(m(x,z),y)+kl)/len(index)

    warm=torch.optim.Adam(p+o,lr=.04)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(777)
        m.eval().requires_grad_(False)
        for _ in range(steps):
            warm.zero_grad()
            variational().backward()
            warm.step()
        m.train().requires_grad_(True)
    opt=torch.optim.Adam([{"params":m.parameters(),"lr":.001},{"params":p+o,"lr":.04}])
    eps=prior_samples(8)
    w=1+(x[-1]<=18).float()
    for _ in range(_cfg["train_phase2"]["epochs"]):
        opt.zero_grad()
        elbo_loss=variational()
        err=(m(x,eps).mean(1)-y)/20
        loss=elbo_loss+10*(torch.log1p(err.square())*w/w.mean()).mean()
        loss.backward()
        opt.step()
    calibrate(m,x,y)
    design,base=residual_inputs(m,tr.drop(columns="MTX"))
    c=ResidualCalibrator().fit(design,np.log(tr.MTX.to_numpy()/base),tr.ID2,tr.group_id)
    return steps,b,predict_test(m,c,va.drop(columns="MTX"))


if __name__=="__main__":
    d,_=load_and_clean_data()
    it=list(GroupKFold(5,shuffle=True,random_state=SEED).split(d,groups=d.ID2))
    jobs=[(n,(i,d,a,b))
          for n in [0,8,24] for i,(a,b) in enumerate(it)]
    out=np.empty(len(d))
    y=d.MTX.to_numpy()
    with ProcessPoolExecutor(4) as pool:
        for k,(n,b,p) in enumerate(pool.map(pilot,jobs)):
            out[b]=p
            if k%5==4:
                report(n,y,out)
                for mask in [d.TAD.between(3,18),d.TAD.between(6,15)]:
                    print(mask.sum(), r2_score(y[mask],out[mask]))
