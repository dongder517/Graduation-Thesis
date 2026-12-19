"""全批训练。训练疗程的变分参数不进入预测模型或验证流程。"""
import copy

import numpy as np
import torch
from torch.nn.functional import softplus

from data_process import _cfg
from model import NeuroPK_Phase2, kl_divergence_standard_normal, reparameterize
from predict import predict_test, time_basis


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


def train_phase2(model_p2, train, val):
    inputs, target = train
    cfg = _cfg["train_phase2"]
    mu, log_var = [torch.nn.Parameter(torch.zeros(len(inputs[0]), 4)) for _ in range(2)]
    optimizer = torch.optim.Adam([{"params": model_p2.parameters(), "lr": cfg["lr"]},
                                  {"params": [mu, log_var], "lr": cfg["vi_lr"]}])
    best_sse, best_epoch = float("inf"), 0
    for epoch in range(1, cfg["epochs"] + 1):
        model_p2.train()
        optimizer.zero_grad()
        z = reparameterize(mu, log_var, cfg["n_samples"])
        pred = model_p2(inputs, z)
        loss = (reconstruction(pred, target) + kl_divergence_standard_normal(mu, log_var).sum()) / len(mu)
        loss.backward()
        optimizer.step()
        sse = (predict_test(model_p2, val[0]) - val[1]).square().sum().item()
        if not np.isfinite(sse):
            raise ValueError("验证误差非有限")
        if sse < best_sse:
            best_sse, best_epoch = sse, epoch
            best_state = copy.deepcopy(model_p2.state_dict())
        elif epoch - best_epoch >= cfg["patience"]:
            break
    print("best epoch", best_epoch)
    model_p2.load_state_dict(best_state)
    calibrate(model_p2, inputs, target)
    return model_p2


@torch.no_grad()
def calibrate(model_p2, inputs, target):
    cfg = _cfg["calibration"]
    basis = time_basis(inputs[-1])
    residual = target.log() - predict_test(model_p2, inputs).log()
    b = model_p2.calibration
    ridge = cfg["ridge"] * torch.eye(len(b))
    for _ in range(20):
        w = ((residual - basis @ b).square() + cfg["delta"] ** 2).rsqrt()
        b.copy_(torch.linalg.solve((basis.T * w) @ basis + ridge, basis.T @ (w * residual)))
