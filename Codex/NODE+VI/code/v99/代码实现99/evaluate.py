# ==============================================================
# evaluate.py —— 评价指标
# ==============================================================
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

with open(Path(__file__).parent / 'config.json', 'r', encoding='utf-8') as f:
    _cfg = json.load(f)

_EVAL = _cfg['evaluate']


def calculate_clinical_metrics(y_true, y_pred):
    if y_true.shape != y_pred.shape or y_true.ndim != 1 or not np.isfinite(y_pred).all():
        raise ValueError("预测和观测必须逐点对齐且有限")
    if not np.isfinite(y_true).all() or (y_true <= 0).any() or (y_pred <= 0).any():
        raise ValueError("需要有限正值")
    ratio_low = _EVAL['ratio_low']
    ratio_high = _EVAL['ratio_high']

    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mpe = np.mean((y_pred - y_true) / y_true) * 100
    mape = np.mean(np.abs((y_pred - y_true) / y_true)) * 100
    ratio = y_pred / y_true
    gmfe_acc = np.mean((ratio > ratio_low) & (ratio < ratio_high)) * 100
    return {"R2": r2, "RMSE": rmse, "MPE(%)": mpe, "MAPE(%)": mape, "2-Fold(%)": gmfe_acc}
