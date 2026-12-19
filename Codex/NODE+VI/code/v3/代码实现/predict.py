"""冷启动只用条件先验，同一组对称样本用于每位患者。"""
import numpy as np
import pandas as pd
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
def prior_mean(model_p2, inputs):
    model_p2.eval()
    generator = torch.Generator().manual_seed(SEED)
    eps = torch.randn(1, _cfg["predict"]["n_samples"] // 2, 4, generator=generator)
    return model_p2(inputs, torch.cat([eps, -eps], dim=1)).mean(1)


def early_basis(inputs, pred):
    static, dynamic, _, _, idx, tad = inputs
    return torch.cat([static[idx], dynamic[idx], (tad.log1p() - 2.4)[:, None],
                      (pred.log() - 3)[:, None], torch.ones_like(pred[:, None])], dim=1)


@torch.no_grad()
def predict_test(model_p2, inputs):
    pred = prior_mean(model_p2, inputs)
    t = inputs[-1]
    limit = _cfg["calibration"]["max_log"]
    early = (t / 6).clamp(max=1) * (early_basis(inputs, pred) @ model_p2.early)
    late = time_basis(t) @ model_p2.calibration
    h = ((24 - t) / 6).clamp(0, 1)
    return pred * (h * early + (1 - h) * late).clamp(-limit, limit).exp()


def predict_history(frame, cold, delay_hours=None):
    """独立的回顾性历史模拟。只取同人此前疗程，按本次给药开始冻结。"""
    cfg = _cfg["history"]
    delay = pd.Timedelta(hours=cfg["delay_hours"] if delay_hours is None else delay_hours)
    if delay < pd.Timedelta(0) or not frame.index.is_unique:
        raise ValueError("历史延迟必须非负，记录索引必须唯一")
    timeline = frame[["ID2", "group_id", "start", "stamp", "TAD"]].copy()
    timeline["cold"] = cold
    timeline["early"] = timeline.TAD <= 18
    result = pd.Series(cold.copy(), index=frame.index)
    for _, patient in timeline.groupby("ID2"):
        past = {True: [], False: []}
        for _, course in patient.groupby("group_id", sort=True):
            cutoff = course.start.iloc[0] - delay
            phases = list(course.groupby("early"))
            for phase, rows in phases:
                history = [value for stamp, value in past[phase] if stamp <= cutoff]
                shift = sum(history) / (len(history) + cfg["shrinkage"])
                result.loc[rows.index] = rows.cold * np.exp(shift)
            # 当前整疗程先完成预测，再将其结果存入历史，由后来疗程检查可用时间。
            for phase, rows in phases:
                actual = frame.loc[rows.index, "MTX"]
                error = np.log(actual / rows.cold).clip(-cfg["clip"], cfg["clip"])
                past[phase].append((rows.stamp.max(), error.mean()))
    return result.to_numpy()


@torch.no_grad()
def extract_pk_params(model_p2, inputs):
    model_p2.eval()
    return model_p2.net(*inputs[:3]).exp()
