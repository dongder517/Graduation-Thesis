"""给定给药方案与基线，对未见患者的随机效应按先验积分。"""
import torch
from data_process import _cfg, create_inputs
from model import prior_samples


@torch.no_grad()
def prior_mean(model_p2, inputs):
    model_p2.eval()
    return model_p2(inputs, prior_samples(_cfg["predict"]["n_samples"])).mean(1)


def predict_test(model_p2, frame):
    if {"MTX", "7-OH MTX"}.intersection(frame):
        raise ValueError("预测接口禁止携带目标列")
    return prior_mean(model_p2, create_inputs(frame)).double().numpy()


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:3]).exp()
