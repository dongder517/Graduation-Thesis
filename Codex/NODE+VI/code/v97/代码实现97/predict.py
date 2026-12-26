"""给定给药方案与基线，对未见患者的随机效应按先验积分。"""
import torch
from data_process import _cfg, create_inputs
from model import prior_samples


@torch.no_grad()
def prior_mean(model_p2, inputs):
    model_p2.eval()
    eps, weights = prior_samples(_cfg["predict"]["order"])
    weights = weights.double()
    weights = weights / weights.sum()
    return (model_p2(inputs, eps).double().log() @ weights).exp()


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
    intercept = -torch.expm1(-remaining[:, :1])
    return log_p, torch.cat([torch.ones_like(intercept), intercept,
                             (1.-share)*parts, share*parts], 1)


def predict_test(model_p2, frame):
    if {"MTX", "7-OH MTX"}.intersection(frame):
        raise ValueError("预测接口禁止携带目标列")
    log_p, basis = decay_basis(model_p2, create_inputs(frame))
    return (log_p + basis @ model_p2.correction).exp().numpy()


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:2]).exp()
