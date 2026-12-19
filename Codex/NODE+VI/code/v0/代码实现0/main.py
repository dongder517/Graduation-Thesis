# ==============================================================
# main.py —— 主流程： data_process / train / predict / evaluate
# ==============================================================
import json
from pathlib import Path

import numpy as np
import torch

from data_process import (
    load_and_clean_data, split_and_normalize, build_dataloaders
)
from train import train_phase1, train_phase2, set_seed
from predict import predict_test, extract_pk_params
from evaluate import calculate_clinical_metrics

with open(Path(__file__).parent / 'config.json', 'r', encoding='utf-8') as f:
    _cfg = json.load(f)

SEED = _cfg['SEED']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_DATA = _cfg['data']
_EXP = _cfg.get('experiment', {})


def run_experiment(exp_name, use_log_pk=None, use_log_conc=None):
    if use_log_pk is None:
        use_log_pk = _EXP.get('use_log_pk', True)
    if use_log_conc is None:
        use_log_conc = _EXP.get('use_log_conc', True)

    print(f"\n{'=' * 60}\nRunning: {exp_name}\n{'=' * 60}")
    set_seed(SEED)
    print(f"Running on device: {DEVICE}")

    # ---------- data_process ----------
    train_full_df, test_df_raw, PK_STATS = load_and_clean_data()
    train_df, val_df, test_df = split_and_normalize(train_full_df, test_df_raw)
    train_loader, val_loader, test_loader = build_dataloaders(
        train_df, val_df, test_df, train_full_df, test_df_raw,
        BATCH_SIZE=_DATA['batch_size']
    )

    # ---------- train ----------
    train_phase1(train_loader, val_loader, PK_STATS)
    model_p2, best_state = train_phase2(
        train_loader, val_loader, PK_STATS,
        use_log_pk=use_log_pk, use_log_conc=use_log_conc
    )

    # ---------- predict ----------
    test_preds, test_targets = predict_test(model_p2, test_loader, use_log_conc=use_log_conc)
    df_params = extract_pk_params(model_p2, test_loader)

    # ---------- evaluate ----------
    test_metrics = calculate_clinical_metrics(np.array(test_targets), np.array(test_preds))
    print("Test Set Metrics:", test_metrics)

    return model_p2.state_dict(), test_metrics


if __name__ == "__main__":
    best_state, _ = run_experiment(
        _EXP.get("exp_name", "FT-Transformer + Gating with Neural ODE + VI"),
        use_log_pk=_EXP.get("use_log_pk", True),
        use_log_conc=_EXP.get("use_log_conc", True)
    )