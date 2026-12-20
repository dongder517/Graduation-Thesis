"""神经参数化二室 ODE 与 log PK 随机效应。"""
import numpy as np
import torch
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
    @staticmethod
    def modes(cl, v1, v2, q):
        k10, k12, k21 = cl / v1, q / v1, q / v2
        total = k10 + k12 + k21
        alpha = (total + (total.square() - 4 * k10 * k21).sqrt()) / 2
        beta = k10 * k21 / alpha
        weight = (alpha - k21) / (alpha - beta)
        return ((alpha, weight), (beta, 1 - weight))

    def forward(self, params, segments, index, tad, crcl=None):
        cl, v1, v2, q = params.double().exp().unbind(-1)
        parent = self.modes(cl, v1, v2, q)
        amt, duration, lag = segments.double()[:, None].unbind(-1)

        def component(rate):
            rd = rate.unsqueeze(-1) * duration.clamp_min(1e-8)
            end = (amt * (-torch.expm1(-rd) / rd) * torch.exp(-rate.unsqueeze(-1) * lag)).sum(-1)
            return end[index] * torch.exp(-rate[index] * tad[:, None])

        terms = [(r, w[index], component(r)) for r, w in parent]
        mtx = sum(w * f for _, w, f in terms) / v1[index]
        if crcl is None:
            return mtx.to(params.dtype)

        cfg = _cfg["metabolite"]
        clm = 2.0 + 0.0123 * (crcl[:, None].double().clamp_max(140) - 87)
        metabolite = self.modes(clm, cfg["vc"], cfg["vp"], cfg["q"])
        total = 0.
        for s, v in metabolite:
            fs = component(s)
            for r, w, fr in terms:
                gap = s - r
                h = 1e-7
                near = gap.abs() < h
                divided = (fr - fs) / gap.masked_fill(near, 1)[index]
                if near.any():
                    mid = (r + s) / 2
                    limit = (component(mid - h) - component(mid + h)) / (2*h)
                    divided = torch.where(near[index], limit, divided)
                total = total + v[index] * w * divided
        oh = total * (cl/v1)[index] * cfg["fraction"] / cfg["vc"]
        return mtx.to(params.dtype), oh.to(params.dtype)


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

    def forward(self, inputs, z, joint=False):
        x_static, x_dynamic, clinical, segments, index, tad = inputs
        params = self.net(x_static, x_dynamic, clinical)[:, None] + self.omega * z
        if joint:
            p, m = self.ode_solver(params, segments, index, tad, clinical[:, 0])
            return p.clamp_min(1e-12), m.clamp_min(1e-12)
        return self.ode_solver(params, segments, index, tad).clamp_min(1e-12)


class ResidualCalibrator:
    """按指定查询时间选择训练好的残差模型。"""
    def __init__(self):
        options = _cfg["residual"].copy()
        self.boundary = options.pop("boundary")
        self.offset = options.pop("offset")
        self.models = [HistGradientBoostingRegressor(
            loss="absolute_error", random_state=_cfg["SEED"], early_stopping=False, **options
        ) for _ in range(4)]

    @staticmethod
    def weights(keys, power):
        freq = keys.groupby(keys).transform("size").to_numpy()
        weight = freq ** (-float(power))
        return weight

    def fit(self, x, residual, patients, courses):
        early = x.TAD.to_numpy() <= self.boundary
        power = _cfg["frequency_power"]
        weights = [None, self.weights(patients, power)[early],
                   self.weights(patients[early], power), self.weights(courses, 1)[~early]]
        for model, mask, weight in zip(self.models, (early, early, early, ~early), weights):
            if weight is not None:
                weight = weight / weight.mean()
            model.fit(x.loc[mask], residual[mask].clip(-3, 3), sample_weight=weight)
        return self

    def predict(self, x):
        t = x.TAD.to_numpy()
        early = t <= self.boundary
        result = np.empty(len(x))
        if early.any():
            u, a, b = [np.exp(m.predict(x.loc[early]) + self.offset[0]) for m in self.models[:3]]
            gate = np.clip((t[early] - 4) / 3, 0, 1)
            result[early] = (1 - gate) * u + gate * (a + b) / 2
        if (~early).any():
            result[~early] = np.exp(self.models[3].predict(x.loc[~early]) + self.offset[1])
        return result
