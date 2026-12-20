"""冷启动只用条件先验，同一组对称样本用于每位患者。"""
import numpy as np
import torch
from model import prior_samples
from data_process import _cfg, features, labs, time_features, create_inputs


def time_basis(tad):
    knots = tad.new_tensor(_cfg["calibration"]["hours"]).log1p()
    t = tad.log1p().clamp(knots[0], knots[-1])
    j = torch.searchsorted(knots, t).clamp(1, len(knots) - 1)
    u = (t - knots[j - 1]) / (knots[j] - knots[j - 1])
    return tad.new_zeros(len(tad), len(knots)).scatter_(
        1, torch.stack([j - 1, j], 1), torch.stack([1 - u, u], 1))


@torch.no_grad()
def prior_mean(model_p2, inputs):
    model_p2.eval()
    return model_p2(inputs, prior_samples(_cfg["predict"]["n_samples"])).mean(1)


def early_basis(inputs, pred):
    static, dynamic, _, _, idx, tad = inputs
    return torch.cat([static[idx], dynamic[idx], (tad.log1p() - 2.4)[:, None],
                      (pred.log() - 3)[:, None], torch.ones_like(pred[:, None])], dim=1)


@torch.no_grad()
def predict_base(model_p2, inputs):
    pred = prior_mean(model_p2, inputs)
    t = inputs[-1]
    limit = _cfg["calibration"]["max_log"]
    early = (t / 6).clamp(max=1) * (early_basis(inputs, pred) @ model_p2.early)
    late = time_basis(t) @ model_p2.calibration
    h = ((24 - t) / 6).clamp(0, 1)
    return pred * (h * early + (1 - h) * late).clamp(-limit, limit).exp()


def residual_inputs(model_p2, frame):
    if {"MTX", "7-OH MTX"}.intersection(frame):
        raise ValueError("预测接口禁止携带目标列")
    cols = (features + time_features + ["dose_time", "TAD"] + labs[:11]
            + ["dose_bsa", "fraction", "rate", "hour"] + labs[11:]
            + ["course", "dose_ratio", "cr_ratio"])
    pred = predict_base(model_p2, create_inputs(frame)).double().numpy()
    return frame[cols].assign(log_pk=np.log(pred)), pred


def predict_test(model_p2, calibrator, frame):
    x, pred = residual_inputs(model_p2, frame)
    out = pred * calibrator.predict(x)
    t = x.TAD.to_numpy()
    gate = np.clip((t-4)/3, 0, 1) * np.clip((20-t)/4, 0, 1)
    active = gate > 0
    if active.any():
        log_ratio = calibrator.ordered.predict(x.loc[active], thread_count=1)
        alt = pred[active] * np.exp(log_ratio + calibrator.ordered_offset)
        out[active] += gate[active] * (alt - out[active])
    g = _cfg["ratio"]["weight"] * np.clip((t-6)/2, 0, 1) * np.clip((20-t)/4, 0, 1)
    use = g > 0
    if use.any():
        mean = pred[use] * calibrator.ratio.predict(x.loc[use])
        out[use] += g[use] * (mean - out[use])
    blend = 0.5 * np.clip((t-3)/2, 0, 1) * np.clip((18-t)/3, 0, 1)
    mask = blend > 0
    if mask.any():
        robust = pred[mask] * calibrator.robust.predict(x.loc[mask])
        out[mask] += blend[mask] * (robust - out[mask])
    b, d = _cfg["late_shift"]
    middle = np.clip((t-21)/6, 0, 1) * np.clip((54-t)/6, 0, 1)
    late = np.clip((t-84)/24, 0, 1)
    return out * np.exp(b*middle + d*late)


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:3]).exp()
