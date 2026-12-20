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


def typical_concentration(model_p2, inputs, filtration=None):
    _, _, clinical, segments, index, tad = inputs
    crcl, alb, age = clinical.double().unbind(-1)
    if filtration is not None:
        crcl = filtration
    values = clinical.new_tensor(_cfg["model"]["pk_init"], dtype=torch.double).repeat(len(age), 1)
    values[:, 0] *= (crcl/98)**.49 * (alb/40)**.35 * (.89**(age > 60).double())
    cfg = _cfg["propagation"]
    def curve(shift):
        return model_p2.ode_solver(values.log()[:, None] + shift, segments.double(), index, tad.double())
    step = torch.eye(4, dtype=torch.double) * cfg["step"]
    slope = (curve(step).log() - curve(-step).log()) / (2 * cfg["step"])
    var = slope.square() @ slope.new_tensor(cfg["variances"])
    return curve(0)[:, 0].numpy(), (var + cfg["error"]**2).sqrt().numpy()


def residual_inputs(model_p2, frame):
    if {"MTX", "7-OH MTX"}.intersection(frame):
        raise ValueError("预测接口禁止携带目标列")
    cols = (features + time_features + ["dose_time", "TAD"] + labs[:11]
            + ["dose_bsa", "fraction", "rate", "hour"] + labs[11:]
            + ["course", "dose_ratio", "cr_ratio"])
    inputs = create_inputs(frame)
    pred = predict_base(model_p2, inputs).double().numpy()
    early = frame.TAD.to_numpy() <= _cfg["residual"]["boundary"]
    other = pred.copy()
    sd, sd_gfr = np.ones_like(pred), np.ones_like(pred)
    if early.any():
        base = frame.drop_duplicates("group_id")
        gfr = torch.tensor(base.eGFR1.to_numpy(), dtype=torch.double)
        area = torch.tensor(base.BSA2.to_numpy(), dtype=torch.double)
        absolute = gfr * area / _cfg["indexed_area"]
        alt, sd_gfr = typical_concentration(model_p2, inputs, absolute)
        other[early] *= (alt[early] / other[early]) ** _cfg["reference_weight"]
        ref, sd = typical_concentration(model_p2, inputs)
        pred[early] *= (ref[early] / pred[early]) ** _cfg["reference_weight"]
    return frame[cols].assign(log_pk=np.log(pred), pk_gfr=other, sd=sd, sd_gfr=sd_gfr), pred


def predict_test(model_p2, calibrator, frame):
    x, pred = residual_inputs(model_p2, frame)
    out = pred * calibrator.predict(x)
    t = x.TAD.to_numpy()
    single = x.fraction.to_numpy() == 1
    gate = np.clip((t-6)/2, 0, 1) * np.clip((18-t)/3, 0, 1)
    out *= np.exp(-_cfg["single_offset_fraction"] * calibrator.offset[0] * gate * single)
    use = gate > 0
    if use.any():
        smooth = pred[use] * calibrator.kernel.predict(x.loc[use])
        out[use] += _cfg["kernel"]["weight"] * gate[use] * (smooth - out[use])
    b, d = _cfg["late_shift"]
    middle = np.clip((t-21)/6, 0, 1) * np.clip((54-t)/6, 0, 1)
    late = np.clip((t-84)/24, 0, 1)
    return calibrator.adjust_late(x, out * np.exp(b*middle + d*late))


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:3]).exp()
