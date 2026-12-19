"""冷启动只用条件先验，同一组对称样本用于每位患者。"""
import torch
from data_process import SEED, _cfg


def time_basis(tad):
    knots = tad.new_tensor(_cfg["calibration"]["hours"]).log1p()
    t = tad.log1p().clamp(knots[0], knots[-1])
    j = torch.searchsorted(knots, t).clamp(1, len(knots) - 1)
    u = (t - knots[j - 1]) / (knots[j] - knots[j - 1])
    return tad.new_zeros(len(tad), len(knots)).scatter_(
        1, torch.stack([j - 1, j], 1), torch.stack([1 - u, u], 1))


@torch.no_grad()
def predict_test(model_p2, inputs):
    model_p2.eval()
    generator = torch.Generator().manual_seed(SEED)
    eps = torch.randn(1, _cfg["predict"]["n_samples"] // 2, 4, generator=generator)
    pred = model_p2(inputs, torch.cat([eps, -eps], dim=1)).mean(1)
    return pred * (time_basis(inputs[-1]) @ model_p2.calibration).exp()


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:3]).exp()
