"""冷启动只用条件先验，同一组对称样本用于每位患者。"""
import torch
from data_process import SEED, _cfg


@torch.no_grad()
def predict_test(model_p2, inputs):
    model_p2.eval()
    generator = torch.Generator().manual_seed(SEED)
    eps = torch.randn(1, _cfg["predict"]["n_samples"] // 2, 4, generator=generator)
    return model_p2(inputs, torch.cat([eps, -eps], dim=1)).mean(1)


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:3]).exp()
