"""新患者仅用先验。入口拒绝任何不在预测白名单中的字段。"""
import numpy as np
import torch

from data_process import HERE, _cfg, create_inputs, require
from model import NeuroPK_Phase2, prior_samples

WEIGHTS = HERE / "model" / "folds.pt"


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


def predict_saved(frame):
    states = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    require(len(states) == _cfg["data"]["folds"], "权重数量错误")
    results = []
    for state, scaler in states:
        model = NeuroPK_Phase2()
        model.load_state_dict(state, strict=True)
        results.append(predict_test(model, frame, scaler))
    return np.mean(results, axis=0)


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:3])[0].exp()
