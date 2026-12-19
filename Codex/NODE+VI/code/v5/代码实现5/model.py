"""神经参数化二室 ODE 与 log PK 随机效应。"""
import numpy as np
import torch
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from data_process import _cfg, features, time_features

_MODEL = _cfg["model"]


class FeatureTokenizer(nn.Module):
    def __init__(self, num_features, token_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, token_dim) * 0.1)
        self.bias = nn.Parameter(torch.randn(num_features, token_dim) * 0.2)

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight + self.bias


class FTTransformerStaticEncoder(nn.Module):
    def __init__(self, num_features, token_dim):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, token_dim)
        self.cls = nn.Parameter(torch.randn(1, 1, token_dim) * 0.1)
        layer = nn.TransformerEncoderLayer(token_dim, _MODEL["n_heads"], 2 * token_dim,
                                           _MODEL["dropout"], batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, _MODEL["n_layers"],
                                                  norm=nn.LayerNorm(token_dim),
                                                  enable_nested_tensor=False)

    def forward(self, x):
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), self.tokenizer(x)], dim=1)
        return self.transformer(tokens)[:, 0]


class FTGatedHybridEncoder(nn.Module):
    def __init__(self, static_dim, dynamic_dim):
        super().__init__()
        d = _MODEL["token_dim"]
        self.static_encoder = FTTransformerStaticEncoder(static_dim, d)
        self.gating_net = nn.Sequential(nn.Linear(dynamic_dim, d), nn.Sigmoid())
        self.head = nn.Linear(static_dim + dynamic_dim + d, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("baseline", torch.tensor(_MODEL["pk_init"]).log())

    def forward(self, x_static, x_dynamic, clinical):
        gated = self.static_encoder(x_static) * self.gating_net(x_dynamic)
        combined = torch.cat([x_static, x_dynamic, gated], dim=1)
        crcl, alb, age = clinical.unbind(-1)
        offset = self.baseline.expand(len(age), -1).clone()
        offset[:, 0] += (0.49 * (crcl / 98).log() + 0.35 * (alb / 40).log()
                         + (age > 60) * clinical.new_tensor(0.89).log())
        return offset + self.head(combined)


class DifferentiableTwoCompSolver(nn.Module):
    def forward(self, params, segments, index, tad):
        """params [疗程,样本,4]，segments [疗程,段,3]，返回 [观测,样本]。"""
        cl, v1, v2, q = params.exp().unbind(-1)
        k10, k12, k21 = cl / v1, q / v1, q / v2
        total = k10 + k12 + k21
        alpha = (total + (total.square() - 4 * k10 * k21).sqrt()) / 2
        beta = k10 * k21 / alpha
        weight = (alpha - k21) / (alpha - beta)
        amt, duration, lag = segments[:, None].unbind(-1)

        def component(rate):
            rd = rate.unsqueeze(-1) * duration.clamp_min(1e-8)
            end = (amt * (-torch.expm1(-rd) / rd) * torch.exp(-rate.unsqueeze(-1) * lag)).sum(-1)
            return end[index] * torch.exp(-rate[index] * tad[:, None])

        return (weight[index] * component(alpha) + (1 - weight[index]) * component(beta)) / v1[index]


def reparameterize(mu, log_var, n_samples):
    eps = torch.randn(len(mu), n_samples // 2, 4)
    return mu[:, None] + (0.5 * log_var[:, None]).exp() * torch.cat([eps, -eps], dim=1)


def kl_divergence_standard_normal(mu, log_var):
    return 0.5 * (mu.square() + log_var.exp() - 1 - log_var).sum(-1)


class NeuroPK_Phase2(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = FTGatedHybridEncoder(len(features), len(time_features))
        self.ode_solver = DifferentiableTwoCompSolver()
        self.register_buffer("omega", torch.tensor(_MODEL["omega"]))
        self.register_buffer("early", torch.zeros(len(features) + len(time_features) + 3))
        self.register_buffer("calibration", torch.zeros(len(_cfg["calibration"]["hours"])))

    def forward(self, inputs, z):
        x_static, x_dynamic, clinical, segments, index, tad = inputs
        params = self.net(x_static, x_dynamic, clinical)[:, None] + self.omega * z
        return self.ode_solver(params, segments, index, tad).clamp_min(1e-12)


class ResidualCalibrator:
    """按指定查询时间选择训练好的残差模型。"""
    def __init__(self):
        options = _cfg["residual"].copy()
        self.boundary = options.pop("boundary")
        self.offset = options.pop("offset")
        self.models = [HistGradientBoostingRegressor(
            loss="absolute_error", random_state=_cfg["SEED"], early_stopping=False, **options
        ) for _ in self.offset]

    def partitions(self, x):
        early = x.TAD.to_numpy() <= self.boundary
        return early, ~early

    def fit(self, x, residual):
        for model, mask in zip(self.models, self.partitions(x)):
            model.fit(x.loc[mask], residual[mask].clip(-3, 3))
        return self

    def predict(self, x):
        result = np.empty(len(x))
        for model, mask, offset in zip(self.models, self.partitions(x), self.offset):
            if mask.any():
                result[mask] = model.predict(x.loc[mask]) + offset
        return result


class TimeKernel:
    """以药量时间重心为参照，校准中早期 log 残差。"""
    def __init__(self):
        self.cfg = _cfg["kernel"]
        self.scaler = StandardScaler()

    def design(self, frame, pred, fit=False):
        x = frame[self.cfg["cols"]].astype(float).copy()
        for col in x:
            if col not in ("Age", "Gender", "hour", "fraction"):
                x[col] = np.log(x[col].clip(lower=0.01))
        x["deviation"] = np.log(pred) - np.log(frame.AMT_TOTAL / 30) + 0.25 * frame.effective_time
        x["time"] = frame.TAD
        if fit:
            self.scaler.fit(x)
        z = self.scaler.transform(x).clip(-3, 3)
        return np.column_stack([z, z * ((frame.TAD.to_numpy()[:, None] - 10) / 7)])

    def fit(self, frame, pred, residual):
        mask = frame.TAD.between(3, 19).to_numpy()
        x = self.design(frame.loc[mask], pred[mask], fit=True)
        self.regressor = KernelRidge(kernel="rbf", alpha=self.cfg["alpha"],
                                     gamma=self.cfg["bandwidth_factor"] / x.shape[1])
        self.regressor.fit(x, residual[mask].clip(-1.5, 1.5))
        return self

    def predict(self, frame, pred):
        return self.regressor.predict(self.design(frame, pred)) + self.cfg["offset"]
