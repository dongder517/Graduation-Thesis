"""给定给药方案与基线，对未见患者的随机效应按先验积分。"""
import numpy as np
import torch
from scipy.optimize import isotonic_regression
from data_process import _cfg, create_inputs, features
from model import prior_samples


@torch.no_grad()
def prior_mean(model_p2, inputs):
    model_p2.eval()
    eps, weights = prior_samples(_cfg["predict"]["order"])
    return model_p2(inputs, eps) @ weights


@torch.no_grad()
def log_anchor(model_p2, inputs):
    _, clinical, segments, index, tad = inputs
    params = model_p2.net.typical(clinical)[:, None]
    reference = model_p2.ode_solver(params, segments, index, tad)[:, 0].clamp_min(1e-12)
    return 0.5 * (reference.double().log() + prior_mean(model_p2, inputs).double().log())


@torch.no_grad()
def decay_basis(model_p2, inputs):
    static, clinical, segments, index, tad = inputs
    knots = tad.new_tensor(_cfg["decay"]["hours"])
    courses = torch.arange(len(static)).repeat_interleave(len(knots))
    grid = (static, clinical, segments, courses, knots.repeat(len(static)))
    log_grid = log_anchor(model_p2, grid).view(len(static), -1)
    log_p = log_anchor(model_p2, inputs)
    remaining = (log_grid[index] - log_p[:, None]).clamp_min(0.)
    width = (log_grid[:, :-1] - log_grid[:, 1:])[index].clamp_min(0.)
    d = torch.minimum((remaining[:, :-1] - remaining[:, 1:]).clamp_min(0.), width)
    right = 0.5 * d.square() / width.clamp_min(1e-15)
    left = d - right
    parts = torch.cat([left, remaining[:, -1:]], 1)
    parts[:, 1:] += right
    kidney = clinical[index, :1].double() / 98.
    share = kidney.square() / (1. + kidney.square())
    intercept = torch.ones_like(share)
    return log_p, torch.cat([intercept, (1.-share)*parts, share*parts], 1)


def trajectory(model_p2, inputs):
    log_p, basis = decay_basis(model_p2, inputs)
    return (log_p + basis @ model_p2.correction).numpy()


def covariates(frame):
    return np.column_stack([frame[features], frame.duration_TOTAL,
                            frame.AMT_0 / frame.AMT_TOTAL])


def project(curves):
    return np.stack([isotonic_regression(row, increasing=False).x for row in curves])


def time_grid():
    cfg = _cfg["boost"]
    return np.linspace(0., np.log1p(cfg["horizon"]), cfg["grid_points"])


def residual_curves(regressor, static):
    times = np.expm1(time_grid()).astype(np.float32)
    design = np.column_stack([np.repeat(static, len(times), axis=0),
                              np.tile(times, len(static))])
    return regressor.predict(design).reshape(len(static), len(times))


def predict_test(model_p2, frame):
    if {"MTX", "7-OH MTX"}.intersection(frame):
        raise ValueError("预测接口禁止携带目标列")
    cfg = _cfg["boost"]
    size = cfg["grid_points"]
    grid = time_grid()
    x, clinical, segments, index, tad = create_inputs(frame)
    groups = torch.arange(len(x)).repeat_interleave(size)
    times = torch.tensor(np.expm1(grid), dtype=tad.dtype).repeat(len(x))
    h = trajectory(model_p2, (x, clinical, segments, groups, times))
    static = covariates(frame.drop_duplicates("group_id"))
    delta = residual_curves(model_p2.residual, static) - model_p2.mean_residual
    curves = project(h.reshape(len(x), size) + cfg["shrinkage"] * delta)
    u = np.log1p(frame.TAD.to_numpy())
    if (u < 0.).any() or (u > grid[-1]).any():
        raise ValueError("请求时刻超出预设网格")
    j = np.searchsorted(grid, u).clip(1, size-1)
    w = (u-grid[j-1])/(grid[j]-grid[j-1])
    i = index.numpy()
    return np.exp((1-w)*curves[i,j-1] + w*curves[i,j])


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:2]).exp()
