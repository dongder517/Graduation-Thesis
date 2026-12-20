"""冷启动只用条件先验，同一组对称样本用于每位患者。"""
import numpy as np
import torch
from scipy.special import roots_hermitenorm
from model import prior_samples
from data_process import _cfg, features, labs, time_features, create_inputs


def time_basis(tad):
    knots = tad.new_tensor(_cfg["calibration"]["hours"]).log1p()
    t = tad.log1p().clamp(knots[0], knots[-1])
    j = torch.searchsorted(knots, t).clamp(1, len(knots) - 1)
    u = (t - knots[j - 1]) / (knots[j] - knots[j - 1])
    return tad.new_zeros(len(tad), len(knots)).scatter_(
        1, torch.stack([j - 1, j], 1), torch.stack([1 - u, u], 1))


@torch.no_grad()
def prior_mean(model_p2, inputs):
    model_p2.eval()
    return model_p2(inputs, prior_samples(_cfg["predict"]["n_samples"])).mean(1)


def early_basis(inputs, pred):
    static, dynamic, _, _, idx, tad = inputs
    return torch.cat([static[idx], dynamic[idx], (tad.log1p() - 2.4)[:, None],
                      (pred.log() - 3)[:, None], torch.ones_like(pred[:, None])], dim=1)


@torch.no_grad()
def predict_base(model_p2, inputs):
    pred = prior_mean(model_p2, inputs)
    t = inputs[-1]
    limit = _cfg["calibration"]["max_log"]
    early = (t / 6).clamp(max=1) * (early_basis(inputs, pred) @ model_p2.early)
    late = time_basis(t) @ model_p2.calibration
    h = ((24 - t) / 6).clamp(0, 1)
    return pred * (h * early + (1 - h) * late).clamp(-limit, limit).exp()


def typical_concentration(model_p2, inputs):
    _, _, clinical, segments, index, tad = inputs
    crcl, alb, age = clinical.double().unbind(-1)
    values = clinical.new_tensor(_cfg["model"]["pk_init"], dtype=torch.double).repeat(len(age), 1)
    values[:, 0] *= (crcl/98)**.49 * (alb/40)**.35 * (.89**(age > 60).double())
    def solve(delta):
        return model_p2.ode_solver(values.log()[:, None]+delta, segments.double(), index, tad.double())
    ref = solve(0)[:, 0]
    variances = values.new_tensor(_cfg["cubature"]["variance"])
    axes = torch.diag(variances.sqrt()) * len(variances)**.5
    marginal = solve(torch.cat([axes, -axes])).log().mean(1)
    return ref.numpy(), (marginal-ref.log()).exp().numpy()


def three_compartment(f, a, b):
    """Arshad 2021 表 3 典型参数，逐段输注，固定效应。"""
    bsa = .007184*f.H**.725*f.BW**.425
    cl = (4.52*(f.Cr/(88.4*.74))**(-.49)*(f.Age/58)**(-.18)
          *(bsa/1.73)**.23*(1-.16*(f.Gender==2))).to_numpy()
    v1, v2, v3, q2, q3 = 4.29, 2.51, 2.36, .37, .02
    cl, v1 = cl*a, v1*b
    h=np.zeros((len(f),3,3))
    h[:,0,0]=(cl+q2+q3)/v1
    for j,v,q in [(1,v2,q2),(2,v3,q3)]:
        h[:,j,j]=q/v
        h[:,j,0]=h[:,0,j]=-q/np.sqrt(v1*v)
    rate,u=np.linalg.eigh(h)
    out=np.zeros_like(rate)
    for col in f.filter(regex="^AMT_[0-9]+$"):
        suffix=col[3:]
        x=rate*f["duration"+suffix].to_numpy()[:,None]
        t=(f.TAD+f["lag"+suffix]).to_numpy()[:,None]
        factor=-np.expm1(-x)/np.where(x>0,x,1)
        out+=f[col].to_numpy()[:,None]*factor*np.exp(-t*rate)
    return np.sum(u[:,0,:]**2*out,axis=1)/v1


def population_three(f):
    """训练和推理共用人群先验，不从患者观测估计随机效应。"""
    use = f.TAD.between(*_cfg["window"]["training_hours"]).to_numpy()
    value = np.ones(len(f))
    spread = np.zeros(len(f))
    if not use.any():
        return value, spread
    rows = f.loc[use]
    grid, weight = roots_hermitenorm(_cfg["window"]["order"])
    weight /= weight.sum()
    cov = _cfg["cl_vc_covariance"]
    root = np.linalg.cholesky([[sum(_cfg["cl_variances"]), cov], [cov, _cfg["vc_variance"]]])
    total = np.zeros(len(rows))
    second = np.zeros(len(rows))
    for i, g in enumerate(grid):
        for j, h in enumerate(grid):
            a, b = np.exp(root @ [g, h])
            p = three_compartment(rows, a, b)
            log_p = np.log(p)
            total += weight[i]*weight[j]*log_p
            second += weight[i]*weight[j]*log_p**2
    value[use] = np.exp(total)
    spread[use] = np.sqrt(np.maximum(0., second-total**2))
    return value, spread


def residual_inputs(model_p2, frame):
    if {"MTX", "7-OH MTX"}.intersection(frame):
        raise ValueError("预测接口禁止携带目标列")
    cols = (features + time_features + ["dose_time", "TAD"] + labs[:11]
            + ["dose_bsa", "fraction", "rate", "hour"] + labs[11:]
            + ["course", "dose_ratio", "cr_ratio"])
    inputs = create_inputs(frame)
    pred = predict_base(model_p2, inputs).double().numpy()
    early = frame.TAD.to_numpy() <= _cfg["residual"]["boundary"]
    factor = np.ones_like(pred)
    if early.any():
        ref, factor = typical_concentration(model_p2, inputs)
        pred[early] *= (ref[early] / pred[early]) ** _cfg["reference_weight"]
    alt = pred.copy()
    alt[early] *= factor[early]**_cfg["cubature"]["power"]
    three, spread = population_three(frame)
    return frame[cols].assign(log_pk=np.log(pred), alt=alt, three=three, spread=spread,
                              **frame[_cfg["history"][0]]), pred


def predict_test(model_p2, calibrator, frame):
    x, pred = residual_inputs(model_p2, frame)
    history = x.drop(columns=["alt", "three", "spread"])
    design = history.drop(columns=_cfg["history"][0])
    out = pred * calibrator.predict(design)
    t = x.TAD.to_numpy()
    peak = t < 7
    if peak.any():
        z = x.alt.to_numpy()[peak]
        alt = z * calibrator.predict_peak(design.loc[peak].assign(log_pk=np.log(z)))
        out[peak] += np.clip((7-t[peak])/3, 0, 1) * (alt-out[peak])
    use = (t > 4) & (t <= calibrator.boundary)
    if use.any():
        branch = pred[use] * calibrator.predict_peak(history.loc[use], start=7)
        out[use] += np.minimum(1, (t[use]-4)/3) * (branch-out[use])
    b, d = _cfg["late_shift"]
    middle = np.clip((t-21)/6, 0, 1) * np.clip((54-t)/6, 0, 1)
    late = np.clip((t-84)/24, 0, 1)
    out *= np.exp(b*middle + d*late)
    tail = _cfg["tail"]
    last = t > tail["start"]
    if last.any():
        g = tail["weight"] * np.minimum(1, (t[last]-tail["start"])/6)
        delta = np.log(calibrator.tail_action(t[last])/out[last])
        shift = np.sign(delta) * np.maximum(abs(delta)-np.log(tail["threshold"]), 0.)
        out[last] *= np.exp(g*shift)
    gate = np.clip(np.minimum(t-6., 15.-t), 0., 1.)
    active = gate > 0
    if active.any():
        local = calibrator.predict_window(x.loc[active], out[active])
        out[active] += _cfg["window"]["weight"] * gate[active] * (local-out[active])
    return out


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:3]).exp()
