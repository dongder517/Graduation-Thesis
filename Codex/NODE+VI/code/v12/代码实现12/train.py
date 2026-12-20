"""全批训练。训练疗程的变分参数不进入预测模型或验证流程。"""
import numpy as np
import torch
from torch.nn.functional import softplus

from data_process import SEED, _cfg, create_dataset_tensors, observation_targets
from model import ResidualCalibrator, NeuroPK_Phase2, kl_divergence_standard_normal, reparameterize
from predict import residual_inputs, prior_mean, time_basis, early_basis


def set_seed(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)


def reconstruction(pred, target):
    a = (target[:, None].log() - pred.log()) / _cfg["model"]["noise"]
    return (softplus(a) + softplus(-a)).mean(1).sum()


def joint_loss(model, inputs, z, target, metabolite):
    p, m = model(inputs, z, joint=True)
    valid = metabolite > 0
    aux = reconstruction(m[valid], metabolite[valid])
    return reconstruction(p, target) + _cfg["metabolite"]["weight"] * aux


def train_phase1(train):
    inputs, target, metabolite = train
    model_p2 = NeuroPK_Phase2()
    cfg = _cfg["train_phase1"]
    optimizer = torch.optim.Adam(model_p2.parameters(), lr=cfg["lr"])
    for _ in range(cfg["epochs"]):
        optimizer.zero_grad()
        loss = joint_loss(model_p2, inputs, 0., target, metabolite) / len(target)
        loss.backward()
        optimizer.step()
    return model_p2


def train_phase2(model_p2, train):
    inputs, target, metabolite = train
    cfg = _cfg["train_phase2"]
    mu, log_var = [torch.nn.Parameter(torch.zeros(len(inputs[0]), 4)) for _ in range(2)]
    optimizer = torch.optim.Adam([{"params": model_p2.parameters(), "lr": cfg["lr"]},
                                  {"params": [mu, log_var], "lr": cfg["vi_lr"]}])
    eps = torch.randn(1, cfg["risk_samples"] // 2, 4,
                      generator=torch.Generator().manual_seed(SEED))
    eps = torch.cat([eps, -eps], dim=1)
    for _ in range(cfg["epochs"]):
        model_p2.train()
        optimizer.zero_grad()
        z = reparameterize(mu, log_var, cfg["n_samples"])
        nll = joint_loss(model_p2, inputs, z, target, metabolite)
        loss = (nll + kl_divergence_standard_normal(mu, log_var).sum()) / len(mu)
        prior = model_p2(inputs, eps).mean(1)
        risk = torch.log1p((prior - target).square() / cfg["risk_scale"] ** 2).mean()
        loss = loss + cfg["risk_weight"] * risk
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


def fit_model(frame):
    aux = torch.tensor(observation_targets(frame.index, "7-OH MTX"), dtype=torch.float32)
    train = (*create_dataset_tensors(frame), aux)
    model_p2 = train_phase2(train_phase1(train), train)
    x, pred = residual_inputs(model_p2, frame.drop(columns="MTX"))
    residual = np.log(frame.MTX.to_numpy() / pred)
    return model_p2, ResidualCalibrator().fit(x, residual, frame.ID2, frame.group_id)
