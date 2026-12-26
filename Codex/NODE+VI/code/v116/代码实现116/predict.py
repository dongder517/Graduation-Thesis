"""新患者仅用先验。入口拒绝任何不在预测白名单中的字段。"""
import numpy as np
import torch

from data_process import _cfg, create_inputs, require
from model import prior_samples

@torch.no_grad()
def prior_mean(model_p2, inputs):
    model_p2.eval()
    eps, weights = prior_samples(_cfg["predict"]["order"])
    weights = weights.double()
    return (model_p2(inputs, eps).log() @ (weights / weights.sum())).exp()


def predict_test(model_p2, frame, scaler):
    p = prior_mean(model_p2, create_inputs(frame, scaler)).numpy()
    require(len(p) == len(frame) and np.isfinite(p).all() and (p > 0).all(), "无效预测")
    return p
