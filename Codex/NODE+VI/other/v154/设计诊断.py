"""Read only training covariates plus D weights. No measured concentrations or held queries."""
import os
import sys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import null_space, orth, solve_triangular
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]/"code/v153/代码实现153"
sys.path.insert(0, str(SOURCE))
os.environ.update(MTX_PROFILE="full", MTX_ARM="D")
from data_process import QUERY, create_inputs, _cfg
from model import NeuroPK_Phase2

SEED = 20261226
plan = pd.read_csv(HERE.parent/"v153/分折.csv", index_col="fold")
ref = pd.read_csv(HERE.parent/"v153/reference.csv", index_col="tag")


def validate(file, expected):
    assert hashlib.sha256(file.read_bytes()).hexdigest() == expected


def derivatives(m, inputs, loc):
    seg, idx, times = inputs[2:]
    zeros = torch.zeros(13, dtype=torch.double)

    def curve(delta):
        r = torch.cat((delta.new_ones(1), delta[4:].tanh().exp()))
        rates = r.expand(len(seg), -1)
        return m.ode_solver((loc+delta[:4])[:, None, :], seg, idx, times, rates)[:, 0].log().numpy()

    def jac(h):
        return np.column_stack([(curve(u)-curve(-u))/(2*h) for u in h*torch.eye(13, dtype=torch.double)])
    a, b = jac(1.e-4), jac(5.e-5)
    assert np.isfinite(curve(zeros)).all()
    np.testing.assert_allclose(a,b,rtol=1.e-5,atol=5.e-7)
    return b


def whiten(jac, subjects, cycles, noise):
    sb, sw = _cfg["cl_variances"]
    omega = np.diag([sb]+_cfg["model"]["distribution_variances"])
    a, b, cov = _cfg["reference_covariance"]
    omega[0,1] = omega[1,0] = cov*np.sqrt(sb*omega[1,1]/(a*b))
    p, k = (_cfg["model"][f"wide_{x}"] for x in ("probability", "ratio"))
    var = noise**2*(1-p+p*k**2)
    result = np.empty_like(jac)
    for person in np.unique(subjects):
        ii = np.flatnonzero(person == subjects)
        x = jac[ii, :4]
        repeat = cycles[ii,None] == cycles[None,ii]
        v = x@omega@x.T + sw*np.outer(x[:,0],x[:,0])*repeat + var*np.eye(len(ii))
        result[ii] = solve_triangular(np.linalg.cholesky(v),jac[ii],lower=True)
    return result


@torch.no_grad()
def diagnose(k):
    f = SOURCE/f"data/full/{k}.fit.csv"
    validate(f, plan.loc[k,"full_fit"])
    frame = pd.read_csv(f, usecols=["patient"]+QUERY, float_precision="round_trip")
    assert "MTX" not in frame
    name = "full_D_"+k
    w = SOURCE/f"model/{name}.pt"
    validate(w, ref.loc[name,"weights"])
    fit = torch.load(w,map_location="cpu",weights_only=True)
    assert fit["task"] == name
    model = NeuroPK_Phase2().eval()
    model.load_state_dict(fit["state"])
    inputs = create_inputs(frame[QUERY],fit['scaler'])
    loc = model.net(*inputs[:3])[0].double()
    clock = model.ode_solver.knots.numpy()
    np.testing.assert_allclose(clock[:6],[0,1,2,4,8,16])
    width = np.diff(clock[:6])
    mass = .5*(width+np.r_[width[1:],0])
    np.testing.assert_allclose(mass,[1,1.5,3,6,4])
    tangent = null_space(np.r_[mass,np.zeros(4)][None,:])
    rng = np.random.default_rng(SEED)
    cycles = frame.drop_duplicates("group_id").reset_index(drop=True)
    assert len(cycles)==len(loc)
    ix = np.array([rng.choice(js) for js in cycles.groupby("patient").indices.values()])
    rng.shuffle(ix)
    a = len(ix)//2
    ix = ix[:2*a]
    paired = np.r_[ix[:a],ix[:a]]
    ts = np.repeat([3.,8.], a)
    designs = {"observed": ([],[]), "early": (ix,np.full(2*a,3.)),
               "middle": (ix,np.full(2*a,8.)), "paired": (paired,ts), "split": (ix,ts)}
    for label,(extra,extra_t) in designs.items():
        ids = torch.cat([inputs[3],torch.tensor(extra,dtype=torch.long)])
        tad = torch.cat([inputs[4].double(),torch.tensor(extra_t,dtype=torch.double)])
        j = derivatives(model,(*inputs[:3],ids,tad),loc)
        subject = cycles.patient.to_numpy()[ids.numpy()]
        z = whiten(j,subject,ids.numpy(),float(model.log_noise.exp()))
        A,B = z[:,:4],z[:,4:]
        rand = rng.normal(size=(len(A),500))
        truth = np.full(4,np.log(1.2))
        y = (A@truth)[:,None]+rand
        last = None
        for mode, nuisance in [("fixed",B[:,:0]),("anchor",B@tangent),("free",B)]:
            U = orth(nuisance)
            F = A-U@(U.T@A)
            sv = np.linalg.svd(F,compute_uv=False)
            assert np.linalg.matrix_rank(F)==4 and len(sv)==4
            if last is not None:
                assert sv[-1]<=last+1.e-8
            last=sv[-1]
            pinv = np.linalg.pinv(F)
            np.testing.assert_allclose(pinv@A,np.eye(4),atol=1.e-8)
            se = np.sqrt(np.diag(np.linalg.inv(F.T@F)))
            error = pinv@y-truth[:,None]
            yield dict(fold=k,design=label,clock=mode,added=len(extra),n=len(ids),
                       clock_rank=U.shape[1],rank=4,smin=sv[-1],condition=sv[0]/sv[-1],
                       rmse_cl=np.mean(error[0]**2)**.5,rmse=np.mean(error**2)**.5,
                       coverage=np.mean(abs(error)<=1.96*se[:,None]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    records = [r for k in ("t2019","t2021","t2023") for r in diagnose(k)]
    assert len(records)==45
    pd.DataFrame(records).to_csv(HERE/"设计诊断.csv",index=False,float_format="%.10g",mode="x")
