"""Development-only prior-risk comparison. Run under v18."""
import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from main import SEED, _cfg, GroupKFold, report, load_and_clean_data, split_and_normalize
from train import (set_seed, train_phase1, combine_effects, reparameterize, calibrate,
                   reconstruction, kl_divergence_standard_normal, create_dataset_tensors)
from predict import residual_inputs, predict_test
from model import ResidualCalibrator
from concurrent.futures import ProcessPoolExecutor
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score


def trial(job):
    i,d,a,b=job
    tr,va,_=split_and_normalize(d.iloc[a],d.iloc[b],d.iloc[b])
    set_seed(SEED+i)
    train=create_dataset_tensors(tr)
    init=train_phase1(train)
    inputs,target=train
    g=torch.tensor(pd.factorize(tr.drop_duplicates("group_id").ID2)[0])
    state=torch.get_rng_state()
    eps=torch.randn(1,4,4,generator=torch.Generator().manual_seed(SEED))
    eps=torch.cat((eps,-eps),dim=1)
    out={}
    for mode in ("scaled_cauchy","soft","huber","weighted"):
        torch.set_rng_state(state)
        m=copy.deepcopy(init)
        p=[torch.nn.Parameter(torch.zeros(int(g.max())+1,4)) for _ in range(2)]
        o=[torch.nn.Parameter(torch.zeros(len(g),1)) for _ in range(2)]
        opt=torch.optim.Adam([{"params":m.parameters(),"lr":.001},{"params":p+o,"lr":.04}])
        for _ in range(24):
            m.train()
            opt.zero_grad()
            z=combine_effects(reparameterize(*p,4),reparameterize(*o,4),g)
            nll=reconstruction(m(inputs,z),target)
            kl=sum(kl_divergence_standard_normal(*q).sum() for q in (p,o))
            err=(m(inputs,eps).mean(1)-target)/20
            if mode=="scaled_cauchy":
                risk=torch.log1p(err.square())
            elif mode=="soft":
                risk=2*((1+err.square()).sqrt()-1)
            elif mode=="huber":
                risk=torch.where(err.abs()<=1,err.square(),2*err.abs()-1)
            else:
                weight=1+(inputs[-1]<=18).float()
                risk=torch.log1p(err.square())*weight/weight.mean()
            loss=(nll+kl)/len(g)+10*risk.mean()
            loss.backward()
            opt.step()
        calibrate(m,inputs,target)
        x,pred=residual_inputs(m,tr.drop(columns="MTX"))
        c=ResidualCalibrator().fit(x,np.log(tr.MTX.to_numpy()/pred),tr.ID2,tr.group_id)
        out[mode]=predict_test(m,c,va.drop(columns="MTX"))
    print("completed fold",i,flush=True)
    return b,out


if __name__=="__main__":
    d,_=load_and_clean_data()
    jobs=[(i,d,a,b) for i,(a,b) in enumerate(GroupKFold(5,shuffle=True,random_state=SEED).split(d,groups=d.ID2))]
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(trial,jobs))
    y=d.MTX.to_numpy()
    for mode in results[0][1]:
        p=np.empty(len(y))
        for b,o in results:
            p[b]=o[mode]
        report(mode,y,p)
        for mask in (d.TAD.between(3,18),d.TAD.between(6,15)):
            print(mask.sum(),r2_score(y[mask],p[mask]))
