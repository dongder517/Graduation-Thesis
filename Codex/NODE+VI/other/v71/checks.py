"""Independent ODE, gradient and no-history validation, without reading fixed targets."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from scipy.linalg import expm
sys.path.insert(0, str(Path.cwd()))
import data_process as dp
import model
import predict


def verify():
    solver = model.DifferentiableThreeCompSolver()
    params = torch.tensor([[[5.,18.,3.,.3]], [[8.,25.,5.,.11]]], dtype=torch.double).log().requires_grad_()
    segments = torch.tensor([[[2500.,.5,3.],[8000.,3.,0]], [[15000.,2.,0],[0.,0.,0]]],dtype=torch.double)
    idx = torch.tensor([0,1,1,0,0,1])
    tad = torch.tensor([0.,0.,8.,9.,40.,120.],dtype=torch.double)
    ref = []
    for i,t in zip(idx,tad):
        cl,v1,v2,q = params.detach().exp().numpy()[i,0]
        v3,q3=model._MODEL["peripheral"]
        a=np.array([[-(cl+q+q3)/v1,q/v2,q3/v3,0],
                    [q/v1,-q/v2,0,0],[q3/v1,0,-q3/v3,0],[0,0,0,0]])
        total = 0.
        for amt,d,lag in segments[i].numpy():
            if d:
                a[0,3] = amt/d
                total += (expm(a[:3,:3]*(t.item()+lag)) @ expm(a*d)[:3,3])[0]/v1
        ref.append(total)
    actual = solver(params,segments,idx,tad).detach().numpy().flatten()
    np.testing.assert_allclose(actual,ref,rtol=1e-9)
    assert torch.autograd.gradcheck(solver,(params,segments,idx,tad))
    u = torch.tensor([.1,-.5,.4],dtype=torch.double,requires_grad=True)
    v = torch.tensor([-.7,0.,.3],dtype=torch.double,requires_grad=True)
    kl = model.kl_divergence_standard_normal
    assert torch.autograd.gradcheck(kl,(u,v))
    du,dv = torch.autograd.grad(kl(u,v).sum(),(u,v))
    torch.testing.assert_close(du,u)
    torch.testing.assert_close(dv,(v.exp()-1)/2)
    print("PASS deterministic propagation, KL gradients", max(abs(actual-ref)))


def isolation():
    reader = pd.read_csv
    raw = reader(dp.DATA/"甲氨蝶呤.csv",encoding="gb18030",skiprows=range(1,5),low_memory=False,
                 usecols=["ID","ID2","AMT","duration","Date","Time"])
    keys = reader(dp.DATA/"test_nn.csv", usecols=[0,3])
    test = raw.ID2.isin(keys.ID2)
    assert not set(raw.ID[test]) & set(raw.ID[~test])
    positions = set(raw.index[(~test)&raw.AMT.isna()]+5)
    assert len(positions)==5478
    def guarded(path, *args, **kw):
        cols = kw["usecols"]
        assert "7-OH MTX" not in cols
        if path.name=="test_nn.csv":
            assert cols==[0,3]
        if "MTX" in cols:
            assert cols==["MTX"]
            assert {i for i in range(1,len(raw)+5) if not kw["skiprows"](i)}==positions
        return reader(path,*args,**kw)
    with patch.object(pd,"read_csv",guarded):
        dev,fixed = dp.load_and_clean_data()
    assert not {"MTX","7-OH MTX"}.intersection(fixed)
    assert not set(fixed.ID2)&set(dev.ID2)
    assert len(fixed)==578 and fixed.ID2.nunique()==76 and fixed.index.is_unique
    assert np.array_equal(fixed.index,keys.iloc[:,0])
    def corrupt(path,*a,**kw):
        f=guarded(path,*a,**kw)
        if "TAD" in f:
            f.loc[f.AMT.isna(),dp.features]=99999
        return f
    with patch.object(pd,"read_csv",corrupt):
        changed,other=dp.load_and_clean_data()
    pd.testing.assert_frame_equal(dev,changed)
    pd.testing.assert_frame_equal(fixed,other)
    x=dev.iloc[:150]
    a=dp.split_and_normalize(x,fixed)[0]
    b=dp.split_and_normalize(x,fixed.assign(Cr=9999))[0]
    pd.testing.assert_frame_equal(a,b)
    dose=raw[raw.AMT.notna()&test].copy()
    dose["start"]=pd.to_datetime(dose.Date+" "+dose.Time,format="mixed")
    dose["duration"]=dose.duration.astype(float)
    dose["end"]=dose.start+pd.to_timedelta(dose.duration,unit="h")
    names=list(dp.features)
    bases=reader(dp.DATA/"甲氨蝶呤.csv",encoding="gb18030",skiprows=range(1,5),usecols=names)
    for row in fixed.itertuples():
        d=dose[(dose.ID2==row.ID2)&(dose.start<=row.stamp)]
        lag=d.start.diff().dt.total_seconds()/3600-d.duration.shift()
        g=(lag.isna()|(lag>12)).cumsum()
        h=d[g==g.max()]
        assert abs((row.stamp-h.end.max()).total_seconds()/3600-row.TAD)<=2/60
        assert h.end.max()<=row.stamp
        np.testing.assert_allclose([row.AMT_TOTAL,row.duration_TOTAL],[h.AMT.sum(),h.duration.sum()])
        np.testing.assert_allclose([getattr(row,n) for n in names],bases.loc[h.index[0], names],equal_nan=True)
        for j,item in enumerate(h.itertuples()):
            np.testing.assert_allclose([getattr(row,f"{s}_{j}") for s in ["AMT","duration","lag"]],
                 [item.AMT,item.duration,max((h.end.iloc[-1]-item.end).total_seconds()/3600,0.)])
    print("PASS patient keys, physical label rows, sampling mutation and 578 dose prefixes")


if __name__=="__main__":
    verify()
    isolation()
