# ==============================================================
# model.py —— 所有网络结构、ODE 求解器、变分推断组件
# ==============================================================
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchdiffeq import odeint

with open(Path(__file__).parent / 'config.json', 'r', encoding='utf-8') as f:
    _cfg = json.load(f)

features = _cfg['features']
time_features = _cfg['time_features']
_MODEL = _cfg['model']


class FeatureTokenizer(nn.Module):
    def __init__(self, num_features, token_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, token_dim))
        self.bias = nn.Parameter(torch.randn(num_features, token_dim))

    def forward(self, x):
        x = x.unsqueeze(-1)
        return x * self.weight + self.bias


class FTTransformerStaticEncoder(nn.Module):
    def __init__(self, num_features, token_dim=None, n_layers=None, n_heads=None):
        super().__init__()
        token_dim = token_dim if token_dim is not None else _MODEL['token_dim']
        n_layers = n_layers if n_layers is not None else _MODEL['n_layers']
        n_heads = n_heads if n_heads is not None else _MODEL['n_heads']
        dropout = _MODEL['dropout']
        projection_dim = _MODEL['projection_dim']
        ffn_multiplier = _MODEL['ffn_multiplier']

        self.tokenizer = FeatureTokenizer(num_features, token_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads,
            dim_feedforward=token_dim * ffn_multiplier,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.flatten_dim = num_features * token_dim
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.output_dim = projection_dim

    def forward(self, x):
        tokens = self.tokenizer(x)
        x_trans = self.transformer(tokens)
        emb = self.projection(x_trans)
        return emb


class FTGatedHybridEncoder(nn.Module):
    def __init__(self, static_dim, dynamic_dim, hidden_dim=None, output_dim=None, pk_stats=None):
        super().__init__()
        hidden_dim = hidden_dim if hidden_dim is not None else _MODEL['hidden_dim']
        output_dim = output_dim if output_dim is not None else _MODEL['output_dim']
        head_hidden = _MODEL['head_hidden']
        pk_min_scale = _MODEL['pk_min_scale']
        pk_max_scale = _MODEL['pk_max_scale']

        self.static_encoder = FTTransformerStaticEncoder(num_features=static_dim)
        STATIC_OUT_DIM = self.static_encoder.output_dim

        self.dynamic_mlp = nn.Sequential(
            nn.Linear(dynamic_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        self.gating_net = nn.Sequential(
            nn.Linear(hidden_dim, STATIC_OUT_DIM),
            nn.ReLU(),
            nn.Linear(STATIC_OUT_DIM, STATIC_OUT_DIM),
            nn.Sigmoid()
        )
        self.head = nn.Sequential(
            nn.Linear(STATIC_OUT_DIM + hidden_dim, head_hidden),
            nn.ReLU(),
            nn.Linear(head_hidden, output_dim)
        )
        self.combined_dim = STATIC_OUT_DIM + hidden_dim

        if pk_stats:
            self.register_buffer(
                'min_log',
                torch.tensor(np.log(pk_stats['min'] * pk_min_scale + 1e-6), dtype=torch.float32)
            )
            self.register_buffer(
                'max_log',
                torch.tensor(np.log(pk_stats['max'] * pk_max_scale + 1e-6), dtype=torch.float32)
            )

    def forward(self, x_static, x_dynamic):
        stat_emb = self.static_encoder(x_static)
        dyn_emb = self.dynamic_mlp(x_dynamic)
        gate = self.gating_net(dyn_emb)
        stat_emb_gated = stat_emb * gate
        combined = torch.cat([stat_emb_gated, dyn_emb], dim=1)
        logits = self.head(combined)
        norm_params = torch.sigmoid(logits)
        out_params = norm_params * (self.max_log - self.min_log) + self.min_log
        return out_params, combined


class TwoCompODEFunc(nn.Module):
    def __init__(self):
        super().__init__()
        self.duration_min = _MODEL['ode_duration_min']

    def forward(self, t, state, cl, v1, q, v2, amt, duration):
        A1, A2 = state[:, 0:1], state[:, 1:2]
        k10 = cl / v1
        k12 = q / v1
        k21 = q / v2
        duration_safe = torch.clamp(duration, min=self.duration_min)
        R = torch.where(t < duration_safe, amt / duration_safe, torch.zeros_like(amt))
        dA1_dt = R - (k10 + k12) * A1 + k21 * A2
        dA2_dt = k12 * A1 - k21 * A2
        return torch.cat([dA1_dt, dA2_dt], dim=1)


class DifferentiableTwoCompSolver(nn.Module):
    def __init__(self):
        super().__init__()
        self.ode_func = TwoCompODEFunc()
        self.method = _MODEL['ode_method']
        self.rtol = _MODEL['ode_rtol']
        self.atol = _MODEL['ode_atol']
        self.t_step = _MODEL['ode_t_step']
        self.params_clamp_max = _MODEL['ode_params_clamp_max']
        self.conc_min = _MODEL['ode_conc_min']

    def forward(self, params, tad, amt, duration):
        batch_size, seq_len = tad.shape
        device = tad.device

        p = torch.exp(torch.clamp(params, max=self.params_clamp_max))
        cl, v1, v2, q = p[:, 0:1], p[:, 1:2], p[:, 2:3], p[:, 3:4]

        amt_scalar = amt[:, 0:1]
        dur_scalar = duration[:, 0:1]

        max_t = torch.max(tad, dim=1)[0]
        t_max = max_t.max().item()
        t_eval = torch.arange(0, t_max + self.t_step * 0.5, self.t_step, device=device)

        A0 = torch.zeros(batch_size, 2, device=device)

        def func(t, state):
            t_batch = t * torch.ones(batch_size, 1, device=device)
            return self.ode_func(t_batch, state, cl, v1, q, v2, amt_scalar, dur_scalar)

        sol = odeint(func, A0, t_eval, method=self.method, rtol=self.rtol, atol=self.atol)
        A1_all = sol[:, :, 0:1]
        C_all = A1_all / (v1.T + 1e-8)
        C_all = C_all.permute(1, 0, 2)

        conc_list = []
        for i in range(batch_size):
            t_i = tad[i, :]
            valid_mask = t_i > 0
            t_valid = t_i[valid_mask]
            conc_i = torch.zeros(seq_len, 1, device=device)
            if len(t_valid) > 0:
                idx = torch.searchsorted(t_eval, t_valid)
                idx = torch.clamp(idx, 1, len(t_eval) - 1)
                left = idx - 1
                right = idx
                t_left = t_eval[left]
                t_right = t_eval[right]
                weight = (t_valid - t_left) / (t_right - t_left + 1e-8)
                C_left = C_all[i, left, 0]
                C_right = C_all[i, right, 0]
                conc_valid = C_left * (1 - weight) + C_right * weight
                conc_i[valid_mask, 0] = conc_valid
            conc_list.append(conc_i)

        conc_batch = torch.stack(conc_list, dim=0)
        return torch.clamp(conc_batch, min=self.conc_min)


# ---- 变分推断模块：重参数化与 KL 散度 ----
def reparameterize(mu, log_var, n_samples=1):
    """重参数化技巧：从 N(mu, sigma^2) 中采样，返回 (batch, n_samples, dim)。"""
    std = torch.exp(0.5 * log_var)
    eps = torch.randn(n_samples, *mu.shape, device=mu.device)
    z = mu.unsqueeze(0) + eps * std.unsqueeze(0)
    return z.permute(1, 0, 2)


def kl_divergence_standard_normal(mu, log_var):
    """KL( N(mu, sigma^2) || N(0, 1) )，返回 (batch,)。"""
    kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
    return kl


class NeuroPK_Phase2(nn.Module):
    def __init__(self, phase1_state_dict, pk_is_log, conc_is_log, pk_stats_dict):
        super().__init__()
        self.net = FTGatedHybridEncoder(
            len(features), len(time_features), pk_stats=pk_stats_dict
        )

        if phase1_state_dict is not None:
            try:
                state = torch.load(phase1_state_dict)
                model_dict = self.net.state_dict()
                pretrained = {k: v for k, v in state.items()
                              if k in model_dict and v.size() == model_dict[k].size()}
                model_dict.update(pretrained)
                self.net.load_state_dict(model_dict)
            except Exception as e:
                print(f"Weights warning: {e}")

        self.ode_solver = DifferentiableTwoCompSolver()
        self.conc_is_log = conc_is_log

        # ---- 残差网络 ----
        resid_hidden = _MODEL['resid_hidden']
        resid_dropout = _MODEL['resid_dropout']
        self.resid_tanh_scale = _MODEL['resid_tanh_scale']
        self.resid_tad_log_offset = _MODEL['resid_tad_log_offset']

        RESID_IN_DIM = self.net.combined_dim + 2
        self.resid_net = nn.Sequential(
            nn.Linear(RESID_IN_DIM, resid_hidden),
            nn.LayerNorm(resid_hidden),
            nn.ReLU(),
            nn.Dropout(resid_dropout),
            nn.Linear(resid_hidden, resid_hidden),
            nn.ReLU(),
            nn.Linear(resid_hidden, 1)
        )
        nn.init.constant_(self.resid_net[-1].weight, 0)
        nn.init.constant_(self.resid_net[-1].bias, 0)

        # ---- 变分编码器 ----
        var_hidden = _MODEL['var_encoder_hidden']
        self.eta_dim = _MODEL['eta_dim']
        self.var_encoder = nn.Sequential(
            nn.Linear(self.net.combined_dim, var_hidden),
            nn.ReLU(),
            nn.Linear(var_hidden, self.eta_dim * 2)  # 4个参数 × 2（mu 和 log_var）
        )
        nn.init.zeros_(self.var_encoder[-1].weight)
        nn.init.zeros_(self.var_encoder[-1].bias)

    def encode_variational(self, embedding):
        params = self.var_encoder(embedding)
        mu = params[:, :self.eta_dim]
        log_var = params[:, self.eta_dim:]
        return mu, log_var

    def forward(self, x_static, x_dyn_norm, x_dyn_raw, n_samples=1):
        params, embedding = self.net(x_static, x_dyn_norm)

        mu, log_var = self.encode_variational(embedding)
        eta_samples = reparameterize(mu, log_var, n_samples)

        preds = []
        for s in range(n_samples):
            eta_s = eta_samples[:, s, :]
            params_perturbed = params + eta_s
            tad, amt, dur = x_dyn_raw[:, 0, :], x_dyn_raw[:, 1, :], x_dyn_raw[:, 2, :]
            conc_linear_base = self.ode_solver(params_perturbed, tad, amt, dur)
            conc_log_base = torch.log(conc_linear_base + 1e-8)

            B, T, _ = conc_linear_base.shape
            emb_expanded = embedding.unsqueeze(1).expand(-1, T, -1)
            tad_feat = torch.log(tad.unsqueeze(-1) + self.resid_tad_log_offset)
            resid_input = torch.cat([emb_expanded, tad_feat, conc_log_base], dim=-1)
            correction_log = torch.tanh(self.resid_net(resid_input)) * self.resid_tanh_scale
            final_log_conc = conc_log_base + correction_log

            if self.conc_is_log:
                preds.append(final_log_conc)
            else:
                preds.append(torch.exp(final_log_conc))

        pred_mean = torch.stack(preds, dim=0).mean(dim=0)
        kl_loss = kl_divergence_standard_normal(mu, log_var).mean()
        return pred_mean, kl_loss