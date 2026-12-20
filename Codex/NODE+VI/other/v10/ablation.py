"""Run with python other/v10/ablation.py from Codex/NODE+VI."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9/代码实现9"))

from data_process import (SEED, _cfg, load_and_clean_data, split_and_normalize,
                          create_dataset_tensors, create_inputs, observation_targets)
from train import set_seed, train_phase1, reconstruction, calibrate
from predict import prior_mean, predict_base, predict_test, residual_inputs
from model import (ResidualCalibrator, ProtocolRegression, reparameterize,
                   kl_divergence_standard_normal)
from evaluate import calculate_clinical_metrics


def compare(fold):
    import copy
    data, test = load_and_clean_data()
    a,b = list(GroupKFold(5,shuffle=True,random_state=SEED).split(data,groups=data.ID2))[fold]
    tr,va,te = split_and_normalize(data.iloc[a], data.iloc[b], test)
    va = va.drop(columns="MTX")
    set_seed(SEED + fold)
    train = create_dataset_tensors(tr)
    inputs, target = train
    init = train_phase1(train)
    rng = torch.get_rng_state()
    cfg = _cfg["train_phase2"]
    eps = torch.randn(1,4,4,generator=torch.Generator().manual_seed(SEED))
    eps = torch.cat([eps, -eps],dim=1)
    out, external = {}, {}
    for name in ["single","zero","risk"]:
        torch.set_rng_state(rng)
        m = copy.deepcopy(init)
        mu,lv = [torch.nn.Parameter(torch.zeros(len(inputs[0]),4)) for _ in range(2)]
        opt = torch.optim.Adam([{"params":m.parameters(),"lr":cfg["lr"]},
                                {"params":[mu,lv],"lr":cfg["vi_lr"]}])
        for epoch in range(1,25):
            m.train()
            opt.zero_grad()
            z = reparameterize(mu,lv,4)
            loss = (reconstruction(m(inputs,z),target)+kl_divergence_standard_normal(mu,lv).sum())/len(mu)
            if name!="single":
                prior = m(inputs,eps).mean(1)
                risk = torch.log1p((prior-target).square()/400).mean()
                loss = loss + (10 if name=="risk" else 0)*risk
            loss.backward()
            opt.step()
            if epoch not in (12,24):
                continue
            # Calibrate on a copy. Do not affect the next SGD update or dropout stream.
            snap = copy.deepcopy(m)
            calibrate(snap, inputs, target)
            key = name+str(epoch)
            x,p = residual_inputs(snap,tr.drop(columns="MTX"))
            model = ResidualCalibrator().fit(x,np.log(tr.MTX.to_numpy()/p),tr.ID2,tr.group_id)
            vx,q = residual_inputs(snap,va)
            out[key] = q*model.predict(vx)
            if key in ("single12","risk24"):
                out[key+"_raw"] = prior_mean(snap, create_inputs(va)).numpy()
                out[key+"_base"] = q
                tx,s = residual_inputs(snap,te)
                external[key] = s*model.predict(tx)
                if key=="risk24":
                    proto = ProtocolRegression().fit(tr.drop(columns="MTX"),p,tr.MTX.to_numpy())
                    out["v9"] = predict_test(snap,model,proto,va)
                    external["v9"] = predict_test(snap,model,proto,te)
                    if "--dev-cache" in sys.argv:
                        np.savez(ROOT/f"other/v10/dev{fold}.npz",a=a,b=b,ptr=p,pva=q,
                                 train=p*model.predict(x),**out)
    print("finished",fold,flush=True)
    return b,out,external


def paired(y,p,q,ids):
    _,idx = np.unique(ids,return_inverse=True)
    g = np.stack([np.bincount(idx, weights=x) for x in
                  [y,y**2,np.ones(len(y)),(y-p)**2,(y-q)**2]],axis=1)
    rng = np.random.default_rng(42)
    yy,yy2,n,ep,eq = g[rng.integers(len(g),size=(5000,len(g)))].sum(axis=1).T
    return np.quantile((eq-ep)/(yy2-yy**2/n),[.025,.975])


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(compare,range(5)))
    dev,test = load_and_clean_data()
    y = dev.MTX.to_numpy()
    preds = {}
    for key in results[0][1]:
        p = np.empty(len(dev))
        for b, oof, _ in results:
            p[b] = oof[key]
        preds[key]=p
        h = dev.TAD.between(3,18).to_numpy()
        print(key, *(round(float(calculate_clinical_metrics(y,p)[k]),6)
                     for k in ["R2","2-Fold(%)","MAPE(%)"]),
              "3-18h", round(calculate_clinical_metrics(y[h],p[h])["R2"],6))
    for key in ("single12","zero24","v9"):
        print("dev paired",key,paired(y,preds["risk24"],preds[key],dev.ID2))
    # Only the three pre-existing versions are evaluated on the original test set.
    ext = {key:np.mean([r[2][key] for r in results],axis=0) for key in results[0][2]}
    y = observation_targets(test.index)
    for key,p in ext.items():
        print("replication",key,calculate_clinical_metrics(y,p))
        if key!="risk24":
            print("test paired",key,paired(y,ext["risk24"],p,test.ID2))
