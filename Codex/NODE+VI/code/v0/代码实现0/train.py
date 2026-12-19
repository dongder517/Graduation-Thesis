# ==============================================================
# train.py —— 两阶段训练
# ==============================================================
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import FTGatedHybridEncoder, NeuroPK_Phase2
from evaluate import calculate_clinical_metrics

with open(Path(__file__).parent / 'config.json', 'r', encoding='utf-8') as f:
    _cfg = json.load(f)

SEED = _cfg['SEED']
features = _cfg['features']
time_features = _cfg['time_features']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_P1 = _cfg['train_phase1']
_P2 = _cfg['train_phase2']


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train_phase1(train_loader, val_loader, PK_STATS, save_path=None):
    """Phase 1：预训练 PK 物理参数（监督 ln_CL/V1/V2/Q）。"""
    set_seed(SEED)
    if save_path is None:
        save_path = _P1['save_path']

    model_p1 = FTGatedHybridEncoder(
        len(features), len(time_features), pk_stats=PK_STATS
    ).to(DEVICE)
    optimizer = optim.Adam(model_p1.parameters(), lr=_P1['lr'])
    criterion = nn.MSELoss()

    print(">>> Phase 1: Pre-training Physics Parameters...")
    best_loss = float('inf')
    trigger = 0

    for epoch in range(_P1['epochs']):
        model_p1.train()
        for b_stat, b_dyn_norm, _, b_pk_raw, b_pk_log, _, _, _ in train_loader:
            b_stat, b_dyn_norm = b_stat.to(DEVICE), b_dyn_norm.to(DEVICE)
            target = b_pk_log.to(DEVICE)
            optimizer.zero_grad()
            pred, _ = model_p1(b_stat, b_dyn_norm)
            loss = criterion(pred, target)
            loss.backward()
            optimizer.step()

        model_p1.eval()
        val_l = 0
        with torch.no_grad():
            for b_stat, b_dyn_norm, _, b_pk_raw, b_pk_log, _, _, _ in val_loader:
                b_stat, b_dyn_norm = b_stat.to(DEVICE), b_dyn_norm.to(DEVICE)
                target = b_pk_log.to(DEVICE)
                pred, _ = model_p1(b_stat, b_dyn_norm)
                val_l += criterion(pred, target).item()

        if val_l < best_loss:
            best_loss = val_l
            torch.save(model_p1.state_dict(), save_path)
            trigger = 0
        else:
            trigger += 1
            if trigger >= _P1['patience']:
                break

    print(f"Phase 1 Best Val Loss: {best_loss:.4f}")
    return best_loss


def train_phase2(train_loader, val_loader, PK_STATS,
                 use_log_pk=True, use_log_conc=True,
                 epoch_print_every=None):
    """Phase 2：联合训练（Neural ODE + 残差 + 变分推断）。"""
    print("\n>>> Phase 2: Joint Training with Variational Inference...")

    if epoch_print_every is None:
        epoch_print_every = _P2['epoch_print_every']

    model_p2 = NeuroPK_Phase2(_P2['phase1_path'], pk_is_log=use_log_pk,
                              conc_is_log=use_log_conc,
                              pk_stats_dict=PK_STATS).to(DEVICE)
    optimizer_p2 = optim.Adam(model_p2.parameters(),
                              lr=_P2['lr'],
                              weight_decay=_P2['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_p2, T_max=_P2['scheduler_T_max'])

    best_val_mae = float('inf')
    trigger = 0
    best_state = None

    huber_delta = _P2['huber_delta']
    LAMBDA_KL = _P2['lambda_kl']
    grad_clip = _P2['grad_clip']
    n_samples_train = _P2['n_samples_train']
    n_samples_val = _P2['n_samples_val']
    weight_base = _P2['weight_base']
    weight_scale = _P2['weight_scale']
    weight_conc_decay = _P2['weight_conc_decay']
    asym_under = _P2['asym_under']
    asym_over = _P2['asym_over']

    for epoch in range(_P2['epochs']):
        model_p2.train()
        train_loss = 0.0
        for batch in train_loader:
            b_stat, b_dyn_norm, b_dyn_raw, _, _, b_conc_raw, b_conc_log, b_mask = \
                [t.to(DEVICE) for t in batch]
            target = b_conc_log if use_log_conc else b_conc_raw
            optimizer_p2.zero_grad()

            pred, kl_loss = model_p2(b_stat, b_dyn_norm, b_dyn_raw, n_samples=n_samples_train)

            diff = pred - target
            conc = b_conc_raw
            weight_mask = weight_base + weight_scale * torch.exp(-conc * weight_conc_decay)
            asym_weight = torch.where(diff < 0, asym_under, asym_over)
            weights = asym_weight * weight_mask

            abs_diff = torch.abs(diff)
            huber_loss = torch.where(abs_diff < huber_delta,
                                     0.5 * diff ** 2,
                                     huber_delta * (abs_diff - 0.5 * huber_delta))
            pred_loss = (huber_loss * weights * b_mask).sum() / (b_mask.sum() + 1e-6)

            loss = pred_loss + LAMBDA_KL * kl_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_p2.parameters(), grad_clip)
            optimizer_p2.step()
            train_loss += loss.item()
        scheduler.step()

        # ---- Validation ----
        model_p2.eval()
        val_loss = 0.0
        val_mae_unweighted = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                b_stat, b_dyn_norm, b_dyn_raw, _, _, b_conc_raw, b_conc_log, b_mask = \
                    [t.to(DEVICE) for t in batch]
                target = b_conc_log if use_log_conc else b_conc_raw

                pred, _ = model_p2(b_stat, b_dyn_norm, b_dyn_raw, n_samples=n_samples_val)

                diff = pred - target
                abs_diff = torch.abs(diff)
                mae_uw = (abs_diff * b_mask).sum() / (b_mask.sum() + 1e-6)
                val_mae_unweighted += mae_uw.item()

                mask_np = b_mask.bool().cpu().numpy()
                pred_real = torch.exp(pred) if use_log_conc else pred
                val_preds.extend(pred_real.cpu().numpy()[mask_np])
                val_targets.extend(b_conc_raw.cpu().numpy()[mask_np])

        metrics = calculate_clinical_metrics(np.array(val_targets), np.array(val_preds))
        if (epoch + 1) % epoch_print_every == 0:
            print(f"Ep {epoch+1:03d} | Val MAE: {val_mae_unweighted:.4f} | "
                  f"R2: {metrics['R2']:.3f} | MAPE: {metrics['MAPE(%)']:.2f}%")


        # if val_mae_unweighted < best_val_mae:
        val_score = 0.5 * metrics['MAPE(%)'] / 100.0 + 0.5 * val_mae_unweighted
        if val_score < best_val_mae:
            best_val_mae = val_mae_unweighted
            best_state = copy.deepcopy(model_p2.state_dict())
            trigger = 0
            torch.save(model_p2.state_dict(), _P2['save_path'])
        else:
            trigger += 1
            if trigger >= _P2['patience']:
                break

    model_p2.load_state_dict(best_state)
    return model_p2, best_state