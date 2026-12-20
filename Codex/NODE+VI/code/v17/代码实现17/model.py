"""神经参数化二室 ODE 与 log PK 随机效应。"""
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from torch import nn

from data_process import _cfg, features, time_features, labs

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
    eps = torch.randn(len(mu), n_samples // 2, mu.shape[-1])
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


class LateDistribution:
    def __init__(self):
        self.forest = ExtraTreesRegressor(random_state=_cfg["SEED"], **_cfg["distribution"])
        self.grid = np.arange(-8., 5.01, .1)
        self.tables = []

    @staticmethod
    def design(x):
        cols = features + time_features + labs + [
            "TAD", "fraction", "rate", "hour", "course", "dose_bsa", "dose_ratio", "cr_ratio", "log_pk"]
        return x[cols].to_numpy()

    def fit(self, x, y, courses):
        mask = x.TAD.to_numpy() > _cfg["residual"]["boundary"]
        weight = ResidualCalibrator.weights(courses, 1)[mask]
        z = np.log(y[mask])
        values = self.design(x.loc[mask])
        bins = np.rint((z+8)*10).astype(int).clip(0, len(self.grid)-1)
        self.forest.fit(values, z, sample_weight=weight)
        self.tables = []
        for tree in self.forest.estimators_:
            count = np.zeros((tree.tree_.node_count, len(self.grid)))
            np.add.at(count, (tree.apply(values), bins), weight)
            total = count.sum(1, keepdims=True)
            np.divide(count, total, out=count, where=total>0)
            self.tables.append(count)
        return self

    def predict(self, x):
        values = self.design(x)
        mass = sum(table[tree.apply(values)]
                   for table, tree in zip(self.tables, self.forest.estimators_)) / len(self.tables)
        if not np.allclose(mass.sum(1), 1):
            raise ValueError("叶概率未归一")
        ratio = np.exp(self.grid[None, :] - self.grid[:, None])
        loss = np.abs(ratio-1)
        cover = (ratio > .5) & (ratio < 2)
        penalty = np.where(x.TAD.to_numpy() > 84, 1., 8.)
        risk = mass @ loss - penalty[:, None] * (mass @ cover)
        return np.exp(self.grid[risk.argmin(1)])
