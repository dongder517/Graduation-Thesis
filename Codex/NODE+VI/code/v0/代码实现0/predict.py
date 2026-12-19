# ==============================================================
# predict.py —— 测试集预测 & PK 参数提取
# ==============================================================
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

with open(Path(__file__).parent / 'config.json', 'r', encoding='utf-8') as f:
    _cfg = json.load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_PRED = _cfg['predict']


def predict_test(model_p2, test_loader, use_log_conc=True, n_samples=None):
    """在测试集上进行多次采样预测，返回真实/预测浓度列表（原始尺度）。"""
    print("\n>>> Evaluating on Test Set...")
    if n_samples is None:
        n_samples = _PRED['n_samples']

    model_p2.eval()
    test_preds, test_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            b_stat, b_dyn_norm, b_dyn_raw, _, _, b_conc_raw, _, b_mask = \
                [t.to(DEVICE) for t in batch]
            pred, _ = model_p2(b_stat, b_dyn_norm, b_dyn_raw, n_samples=n_samples)
            mask_np = b_mask.bool().cpu().numpy()
            pred_real = torch.exp(pred) if use_log_conc else pred
            test_preds.extend(pred_real.cpu().numpy()[mask_np])
            test_targets.extend(b_conc_raw.cpu().numpy()[mask_np])
    return test_preds, test_targets


def extract_pk_params(model_p2, test_loader):
    """提取测试集每个样本的 PK 参数（CL, V1, V2, Q），返回 DataFrame。"""
    param_names = ['CL', 'V1', 'V2', 'Q']
    all_params = []

    with torch.no_grad():
        for batch in test_loader:
            b_stat = batch[0].to(DEVICE)
            b_dyn_norm = batch[1].to(DEVICE)
            params_log, _ = model_p2.net(b_stat, b_dyn_norm)
            all_params.append(torch.exp(params_log).cpu().numpy())

    params = np.concatenate(all_params, axis=0)
    df_params = pd.DataFrame(params, columns=param_names)

    print("\n>>> Test Set Predicted PK Parameters: CL, V1, V2, Q")
    print(df_params.head(20))
    print(df_params.describe())
    return df_params