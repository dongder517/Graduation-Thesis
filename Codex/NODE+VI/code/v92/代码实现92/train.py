"""全批训练。训练疗程的变分参数不进入预测模型或验证流程。"""
import numpy as np
import pandas as pd
import torch

from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from predict import decay_basis, covariates, trajectory, residual_curves
from data_process import _cfg, create_dataset_tensors, create_inputs, split_and_normalize, features
from model import prior_samples, NeuroPK_Phase2, kl_divergence_standard_normal, reparameterize



def set_seed(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)


def reconstruction(pred, target, log_noise):
    add, prop = log_noise.exp()
    variance = add.square() + (prop * pred).square()
    nu = _cfg["model"]["degrees"]
    ratio = (target[:, None] - pred).square()/(nu*variance)
    loss = 0.5 * (variance.log() + (nu+1)*torch.log1p(ratio))
    return loss.mean(1).sum()


def train_phase1(train):
    inputs, target = train
    model_p2 = NeuroPK_Phase2()
    cfg = _cfg["train_phase1"]
    optimizer = torch.optim.Adam(model_p2.parameters(), lr=cfg["lr"])
    for _ in range(cfg["epochs"]):
        optimizer.zero_grad()
        pred, penalty = model_p2(inputs, 0., regularize=True)
        loss = reconstruction(pred, target, model_p2.log_noise) / len(target) + penalty
        loss.backward()
        optimizer.step()
    return model_p2


def combine_effects(patient, occasion, index):
    between, within = _cfg["cl_variances"]
    rho = between / (between + within)
    u = patient[index]
    cl = rho**0.5 * u[..., :1] + (1-rho)**0.5 * occasion
    return torch.cat([cl, u[..., 1:]], dim=-1)


def train_phase2(model_p2, train, patient_index):
    inputs, target = train
    cfg = _cfg["train_phase2"]
    n = len(patient_index)
    patient = [torch.nn.Parameter(torch.zeros(int(patient_index.max())+1, 4)) for _ in range(2)]
    occasion = [torch.nn.Parameter(torch.zeros(n, 1)) for _ in range(2)]

    def variational_loss():
        u = reparameterize(*patient, cfg["n_samples"])
        v = reparameterize(*occasion, cfg["n_samples"])
        z = combine_effects(u, v, patient_index)
        pred, penalty = model_p2(inputs, z, regularize=True)
        kl = sum(kl_divergence_standard_normal(*q).sum() for q in (patient, occasion))
        return (reconstruction(pred, target, model_p2.log_noise) + kl) / n + penalty

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_cfg["local"]["seed"])
        model_p2.eval().requires_grad_(False)
        local = torch.optim.Adam(patient + occasion, lr=cfg["vi_lr"])
        for _ in range(_cfg["local"]["steps"]):
            local.zero_grad()
            variational_loss().backward()
            local.step()
        model_p2.train().requires_grad_(True)

    optimizer = torch.optim.Adam([{"params": model_p2.parameters(), "lr": cfg["lr"]},
                                  {"params": patient + occasion, "lr": cfg["vi_lr"]}])
    scale = target.std(unbiased=False)
    eps, weights = prior_samples()
    for _ in range(cfg["epochs"]):
        model_p2.train()
        optimizer.zero_grad()
        loss = variational_loss()
        prior = model_p2(inputs, eps) @ weights
        err = (prior - target) / scale
        risk = 2 * err.square() / (torch.sqrt(1 + err.square()) + 1)
        loss = loss + cfg["risk_weight"] * risk.mean()
        loss.backward()
        optimizer.step()
    return model_p2


def decision_loss(beta, log_p, basis, y):
    cfg = _cfg["decay"]
    h = log_p + basis @ beta
    pred = np.exp(h)
    ratio = pred / y
    log_err = h - np.log(y)
    scale = y.var()
    pct = np.hypot(ratio - 1, cfg["smooth"])
    robust = np.hypot(log_err, cfg["width"])
    magnitude = np.hypot(1., (pred-y)/np.sqrt(scale))
    loss = 2*(magnitude-1) + pct + robust
    grad = 2*pred*(pred-y)/(scale*magnitude) + (ratio-1)*ratio/pct + log_err/robust
    radius = np.log(_cfg["evaluate"]["ratio_high"])
    smoothing = cfg["transition"] * radius
    hi = expit((radius-log_err)/smoothing)
    lo = expit((-radius-log_err)/smoothing)
    loss += 1 - (hi-lo)
    grad += (hi*(1-hi)-lo*(1-lo))/smoothing
    penalty = cfg["ridge"]*beta
    penalty[0] *= 2
    shifts = beta[1:].reshape(2, -1)
    delta = cfg["ridge"] * np.diff(shifts, axis=1)
    slope_grad = penalty[1:].reshape(2, -1)
    slope_grad[:, :-1] -= delta
    slope_grad[:, 1:] += delta
    value = loss.sum() + 0.5*(beta @ penalty)
    return value, basis.T @ grad + penalty


def fit_decay(model_p2, train):
    inputs, target = train
    log_p, basis = decay_basis(model_p2, inputs)
    dim = basis.shape[1]
    fit = minimize(decision_loss, np.zeros(dim),
                   args=(log_p.numpy(), basis.numpy(), target.double().numpy()), jac=True,
                   bounds=[(None, None)] + [(None, 1.)]*(dim-1),
                   method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-11})
    if not fit.success:
        raise RuntimeError(fit.message)
    model_p2.correction.copy_(torch.from_numpy(fit.x))
    return model_p2


def fit_trajectory(frame):
    train = create_dataset_tensors(frame)
    group = frame.drop_duplicates("group_id").ID2
    patient_index = torch.tensor(pd.factorize(group)[0])
    model_p2 = train_phase2(train_phase1(train), train, patient_index)
    return fit_decay(model_p2, train)


def crossfit(frame):
    raw = frame.copy()
    for c in features:
        raw[c] = raw["raw_"+c]
    folds = GroupKFold(n_splits=_cfg["boost"]["inner_folds"], shuffle=True,
                       random_state=_cfg["SEED"])
    value = np.full(len(frame), np.nan)
    with torch.random.fork_rng(devices=[]):
        for k, (a,b) in enumerate(folds.split(raw, groups=raw.ID2)):
            if not set(raw.ID2.iloc[a]).isdisjoint(raw.ID2.iloc[b]) or np.isfinite(value[b]).any():
                raise ValueError("内折必须按患者隔离且只预测一次")
            torch.manual_seed(_cfg["SEED"] + k)
            f,g = split_and_normalize(raw.iloc[a], raw.iloc[b].drop(columns="MTX"))
            inner = fit_trajectory(f)
            value[b] = trajectory(inner, create_inputs(g))
    if not np.isfinite(value).all():
        raise ValueError("内折预测不完整")
    return value


def fit_base(frame):
    model_p2 = fit_trajectory(frame)
    cfg = _cfg["boost"]
    design = np.column_stack([covariates(frame), frame.TAD])
    residual = np.log(frame.MTX.to_numpy()) - crossfit(frame)
    model_p2.residual = HistGradientBoostingRegressor(
        loss="absolute_error", early_stopping=False, random_state=_cfg["SEED"],
        max_iter=cfg["max_iter"], max_leaf_nodes=cfg["max_leaf_nodes"],
        min_samples_leaf=cfg["min_samples_leaf"], learning_rate=cfg["learning_rate"],
        l2_regularization=cfg["l2_regularization"]).fit(design, residual)
    courses = covariates(frame.drop_duplicates("group_id"))
    model_p2.mean_residual = residual_curves(model_p2.residual, courses).mean(0)
    return model_p2
