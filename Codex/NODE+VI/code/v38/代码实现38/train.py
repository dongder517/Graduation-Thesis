"""全批训练。训练疗程的变分参数不进入预测模型或验证流程。"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
from torch.nn.functional import softplus

from data_process import SEED, _cfg, create_dataset_tensors, split_and_normalize
from model import correlate_effects, prior_samples, ResidualCalibrator, NeuroPK_Phase2, kl_divergence_standard_normal, reparameterize
from predict import residual_inputs, prior_mean, time_basis, early_basis


def set_seed(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)


def reconstruction(pred, target):
    a = (target[:, None].log() - pred.log()) / _cfg["model"]["noise"]
    return (softplus(a) + softplus(-a)).mean(1).sum()


def train_phase1(train):
    inputs, target = train
    model_p2 = NeuroPK_Phase2()
    cfg = _cfg["train_phase1"]
    optimizer = torch.optim.Adam(model_p2.parameters(), lr=cfg["lr"])
    for _ in range(cfg["epochs"]):
        optimizer.zero_grad()
        loss = reconstruction(model_p2(inputs, 0.), target) / len(target)
        loss.backward()
        optimizer.step()
    return model_p2


def combine_effects(patient, occasion, index):
    between, within = _cfg["cl_variances"]
    rho = between / (between + within)
    u = correlate_effects(patient, marginal=False)[index]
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
        pred = model_p2(inputs, z)
        kl = sum(kl_divergence_standard_normal(*q).sum() for q in (patient, occasion))
        return (reconstruction(pred, target) + kl) / n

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
    weight = 1 + (inputs[-1] <= cfg["early_hours"]).float()
    eps = prior_samples(cfg["risk_samples"])
    for _ in range(cfg["epochs"]):
        model_p2.train()
        optimizer.zero_grad()
        loss = variational_loss()
        prior = model_p2(inputs, eps).mean(1)
        err = (prior - target) / cfg["risk_scale"]
        risk = torch.log1p(err.square()) * weight / weight.mean()
        loss = loss + cfg["risk_weight"] * risk.mean()
        loss.backward()
        optimizer.step()
    calibrate(model_p2, inputs, target)
    return model_p2


@torch.no_grad()
def calibrate(model_p2, inputs, target):
    cfg = _cfg["calibration"]
    basis = time_basis(inputs[-1])
    pred = prior_mean(model_p2, inputs)
    residual = target.log() - pred.log()
    mask = (inputs[-1] >= 3) & (inputs[-1] <= 18)
    x = early_basis(inputs, pred)[mask]
    y = residual[mask].clamp(-1.6, 1.6)
    early = model_p2.early
    early.copy_(torch.linalg.solve(x.T @ x + cfg["early_ridge"] * torch.eye(len(early)), x.T @ y))
    early[-1] += 0.5 * (y - x @ early).square().mean()

    b = model_p2.calibration
    ridge = cfg["ridge"] * torch.eye(len(b))
    for _ in range(20):
        w = ((residual - basis @ b).square() + cfg["delta"] ** 2).rsqrt()
        b.copy_(torch.linalg.solve((basis.T * w) @ basis + ridge, basis.T @ (w * residual)))


def fit_base(frame):
    train = create_dataset_tensors(frame)
    group = frame.drop_duplicates("group_id").ID2
    patient_index = torch.tensor(pd.factorize(group)[0])
    return train_phase2(train_phase1(train), train, patient_index)


def crossfit_inputs(raw):
    folds = GroupKFold(_cfg["data"]["inner_folds"], shuffle=True, random_state=SEED)
    held = []
    pred = np.full(len(raw), np.nan)
    for j, (a, b) in enumerate(folds.split(raw, groups=raw.ID2)):
        tr, va = split_and_normalize(raw.iloc[a], raw.iloc[b].drop(columns="MTX"))
        if not set(tr.ID2).isdisjoint(va.ID2):
            raise ValueError("内层患者重叠")
        set_seed(SEED + 1000 + j)
        x, pred[b] = residual_inputs(fit_base(tr), va)
        held.append(x)
    features = pd.concat(held, verify_integrity=True).loc[raw.index]
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError("内层预测缺失或非正")
    np.testing.assert_allclose(features.log_pk, np.log(pred), rtol=1e-10)
    return features, pred


def fit_model(frame, raw):
    if not frame.index.equals(raw.index) or not frame.ID2.equals(raw.ID2):
        raise ValueError("训练表未对齐")
    model_p2 = fit_base(frame)
    x, pred = crossfit_inputs(raw)
    residual = np.log(frame.MTX.to_numpy() / pred)
    calibrator = ResidualCalibrator().fit(x, residual, frame.ID2, frame.group_id, frame.MTX.to_numpy(), pred)
    return model_p2, calibrator
