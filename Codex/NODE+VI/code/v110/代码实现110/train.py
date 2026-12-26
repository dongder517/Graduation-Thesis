"""全批训练。训练疗程的变分参数不进入预测模型或验证流程。"""
import numpy as np
import pandas as pd
import torch

from data_process import _cfg, create_dataset_tensors
from model import correlate_effects, prior_samples, NeuroPK_Phase2, kl_divergence_standard_normal, reparameterize


def set_seed(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)


def reconstruction(pred, target, log_noise):
    y = target.double()[:, None].log()
    z = (y-pred.log()) / log_noise.exp()
    pi = _cfg["model"]["wide_probability"]
    k = _cfg["model"]["wide_ratio"]
    narrow = np.log1p(-pi) - .5*z.square()
    wide = np.log(pi/k) - .5*(z/k).square()
    loss = y + log_noise - torch.logaddexp(narrow, wide)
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
        if not torch.isfinite(loss):
            raise FloatingPointError("训练目标非有限值")
        loss.backward()
        optimizer.step()
    return model_p2


def combine_effects(patient, occasion, index):
    between, within = _cfg["cl_variances"]
    rho = between / (between + within)
    u = correlate_effects(patient, False)[index]
    cl = rho**0.5 * u[..., :1] + (1-rho)**0.5 * occasion
    return torch.cat([cl, u[..., 1:]], dim=-1)


def decision_loss(prior, target):
    cfg = _cfg["train_phase2"]
    ratio = prior / target
    d = ratio.log()
    b = np.log(2.)
    s = cfg["coverage_width"] * b
    hit = torch.sigmoid((b-d)/s) - torch.sigmoid((-b-d)/s)
    a = cfg["relative_width"]
    relative = ((ratio-1).square()+a*a).sqrt() - a
    return (relative + 1 - hit).mean()


def train_phase2(model_p2, train, patient_index):
    inputs, target = train
    cfg = _cfg["train_phase2"]
    n = len(patient_index)
    patient = [torch.nn.Parameter(torch.zeros(int(patient_index.max())+1, 4)) for _ in range(2)]
    occasion = [torch.nn.Parameter(torch.zeros(n, 1)) for _ in range(2)]

    loading = torch.nn.Parameter(torch.zeros(n, 1))
    local_params = patient + occasion + [loading]

    def variational_loss():
        u = reparameterize(*patient, cfg["n_samples"])
        v = reparameterize(*occasion, cfg["n_samples"])
        common = (u[..., :1]-patient[0][:, None, :1]) * (-.5*patient[1][:, None, :1]).exp()
        v = v + loading[:, None] * common[patient_index]
        z = combine_effects(u, v, patient_index)
        pred, penalty = model_p2(inputs, z, regularize=True)
        kl = sum(kl_divergence_standard_normal(*q).sum() for q in (patient, occasion))
        kl = kl + .5*loading.square().sum()
        return (reconstruction(pred, target, model_p2.log_noise) + kl) / n + penalty

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_cfg["local"]["seed"])
        model_p2.eval().requires_grad_(False)
        local = torch.optim.Adam(local_params, lr=cfg["vi_lr"])
        for _ in range(_cfg["local"]["steps"]):
            local.zero_grad()
            variational_loss().backward()
            local.step()
        model_p2.train().requires_grad_(True)

    optimizer = torch.optim.Adam([{"params": model_p2.parameters(), "lr": cfg["lr"]},
                                  {"params": local_params, "lr": cfg["vi_lr"]}])
    scale = target.std(unbiased=False)
    eps, weights = prior_samples()
    for _ in range(cfg["epochs"]):
        model_p2.train()
        optimizer.zero_grad()
        loss = variational_loss()
        prior = (model_p2(inputs, eps).log() @ weights.double()).exp()
        err = (prior - target) / scale
        risk = 2 * err.square() / (torch.sqrt(1 + err.square()) + 1)
        loss = loss + cfg["risk_weight"] * risk.mean() + decision_loss(prior, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("训练目标非有限值")
        loss.backward()
        optimizer.step()
    return model_p2


def refine_population(model, train, n_patients):
    cfg = _cfg["refine"]
    inputs, target = train
    model.eval().requires_grad_(False)
    params = [model.net.head.bias, model.net.velocity.bias]
    dim = sum(a.numel() for a in params)
    cutoff = max(1., (n_patients/(dim+np.log(n_patients)))**.5)
    anchor = [a.detach().clone() for a in params]
    for a in params:
        a.requires_grad_(True)
    z, w = prior_samples()
    y = target.double()
    scale = y.std(unbiased=False)
    optim = torch.optim.LBFGS(params, max_iter=cfg["steps"], line_search_fn="strong_wolfe")

    def closure():
        optim.zero_grad()
        prior = (model(inputs, z).log() @ w.double()).exp()
        u = (prior-y)/scale
        d = (prior/y).log()
        width = cfg["log_width"]
        robust = 2*u.square()/((1+(u/cutoff).square()).sqrt()+1)
        robust = robust + (d.square()+width**2).sqrt()-width
        risk = robust.mean() + decision_loss(prior, y)
        ridge = sum((a-b).square().sum() for a, b in zip(params, anchor))
        objective = risk + .5*cfg["ridge"]*ridge
        objective.backward()
        return objective

    initial = optim.step(closure).item()
    final = closure().item()
    if not np.isfinite(final) or final > initial + 1e-6:
        raise RuntimeError("群体目标优化失败")
    return model.requires_grad_(True)


def fit_base(frame, scaler):
    train = create_dataset_tensors(frame, scaler)
    group = frame.drop_duplicates("group_id").patient
    patient_index = torch.tensor(pd.factorize(group)[0])
    model_p2 = train_phase2(train_phase1(train), train, patient_index)
    return refine_population(model_p2, train, group.nunique())
